"""Auditable candidate control and visual boundary review for pbench.

This module never reads benchmark answers. Demonstration labels must be released
in the public input packet; target candidates always originate from observations.
"""
import json
import math


def extract_object(raw):
    decoder = json.JSONDecoder()
    objects = []
    cursor = 0
    while cursor < len(raw):
        start = raw.find('{', cursor)
        if start < 0:
            break
        try:
            value, length = decoder.raw_decode(raw[start:])
        except ValueError:
            raise ValueError('Truncated or malformed JSON object; nested fragments are not accepted')
        if isinstance(value, dict):
            objects.append(value)
        cursor = start + length
    if len(objects) != 1:
        raise ValueError('Expected exactly one unambiguous complete JSON object')
    return objects[0]


def interval(start, end, duration):
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end)):
        raise ValueError('Finite numeric timestamps required')
    if not 0 <= start < end <= duration:
        raise ValueError('Expected 0 <= start < end <= video duration')
    return float(start), float(end)


def task_rules(packet):
    return json.dumps({'task': packet.get('agent_task', packet['prompt']),
                       'rubric_ids': packet['output_contract']['rubric_ids'],
                       'rule_ids': packet['output_contract']['rule_ids'],
                       'duration_s': packet['output_contract']['duration_s'],
                       'semantics': 'Find full successful AND failed attempts; danger and stagnation are sustained intervals. '
                       'Generated memories are not ground truth. Search all goals and the whole timeline for danger/stagnation. '
                       'Only target observations can establish target events.'}, ensure_ascii=False)


CONTROL = '''Select one evidence tool. Return one JSON object; extra fields and Markdown wrappers are tolerated.
Tools: {"tool":"episodic","query":"failed attempts to close drawer"},
{"tool":"semantic","query":"drawer"}, {"tool":"visual","query":"open drawer"},
{"tool":"inspect","start_s":1.0,"end_s":5.0},
or {"tool":"candidates","events":[{"event_type":"action","rubric_id":"EXACT_PUBLIC_ID",
"start_s":1.0,"end_s":5.0}],"coverage_notes":[]}.
Candidate objects are only proposals, not verified answers. Include repeated failed attempts separately.
Do not infer exact event edges from memory windows. Never omit danger/stagnation search because actions succeeded.'''


def boundary_error(result, frames, stage, last_index):
    """Validate evidence references and the claimed transition, not model accuracy."""
    if result.get('status') == 'uncertain':
        return None
    refs = result.get('frame_ids', [])
    ids = {f['frame_index'] for f in frames}
    if not isinstance(refs, list) or not refs or any(type(i) is not int or i not in ids for i in refs):
        return 'frame_ids must cite only frames in the current TARGET window'
    if not isinstance(result.get('visible_change'), str) or not result['visible_change'].strip():
        return 'Explain the visible evidence for the event transition'
    if result.get('status') == 'bracketed':
        before, after = result.get('before_s'), result.get('after_s')
        times = {f['seconds']: f['frame_index'] for f in frames}
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (before, after)):
            return 'Bracket endpoints must be finite observed timestamps'
        if before not in times or after not in times or before >= after:
            return 'before_s and after_s must be increasing timestamps from the current frame table'
        if times[before] not in refs or times[after] not in refs:
            return 'Cite both bracket endpoint frame indices'
        expected = (False, True) if stage == 'start' else (True, False)
        if (result.get('event_active_before') is not expected[0] or
                result.get('event_active_after') is not expected[1]):
            return 'Start requires inactive-to-active; end requires active-to-inactive. A retained outcome is not an ongoing action'
    elif result.get('status') == 'truncated':
        edge = 0 if stage == 'start' else last_index
        if edge not in ids or edge not in refs or result.get('event_in_progress_at_file_edge') is not True:
            return 'Truncation requires citing the actual file edge AND visible evidence that the event is already/still in progress there'
    else:
        return 'status must be one of bracketed, truncated, uncertain (a single value, never a list of alternatives)'
    return None


def normalize_review(result):
    """Accept unambiguous JSON scalar spelling differences, never invent evidence."""
    result = dict(result)
    refs = result.get('frame_ids')
    if isinstance(refs, list):
        result['frame_ids'] = [int(i) if isinstance(i,str) and i.isascii() and i.isdigit() else i for i in refs]
    for key in ('before_s','after_s'):
        value = result.get(key)
        if isinstance(value,str):
            try:
                number = float(value)
                if math.isfinite(number): result[key] = number
            except ValueError:
                pass
    for key in ('event_active_before','event_active_after','event_in_progress_at_file_edge'):
        if isinstance(result.get(key),str) and result[key].lower() in ('true','false'):
            result[key] = result[key].lower() == 'true'
    return result


class Controller:
    def __init__(self, video, world, model, output, config, packet, demo_videos):
        self.video, self.world, self.model, self.output = video, world, model, output
        self.config, self.packet, self.demo_videos = config, packet, demo_videos
        self.trace_path = output / 'candidate-trace.jsonl'
        self.repairs = 0
        self.cache = {}
        self.pending = []
        self.overview = None

    def trace(self, **record):
        with self.trace_path.open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    def ask(self, messages, stage, validator=None):
        self.model.stage = stage
        for attempt in range(2):
            raw = self.model.generate(messages)
            try:
                result = extract_object(raw)
                if stage in ('start','end','span'):
                    result = normalize_review(result)
                error = validator(result) if validator else None
                if error:
                    raise ValueError(error)
                self.trace(stage=stage, parse='ok', repair=attempt)
                return result
            except ValueError as exc:
                self.trace(stage=stage, parse='error', error=str(exc), repair=attempt)
                if attempt or self.repairs >= 12:
                    raise
                self.repairs += 1
                messages = messages + [{'role':'assistant','content':raw},
                    {'role':'user','content':'Correction: '+str(exc)+'. Use only the current TARGET frame table. '
                     'Return one complete JSON object. If evidence is insufficient return status uncertain; do not invent observations.'}]

    def observe(self, start, end, count, purpose, candidate_id):
        start, end = interval(start, end, self.video.asset['duration_seconds'])
        key = (start, end, count)
        cached = key in self.cache
        if not cached:
            self.cache[key] = self.video.inspect(start, end, count, purpose)
        parts, frames = self.cache[key]
        self.trace(candidate_id=candidate_id, stage=purpose, cache_hit=cached,
                   start_s=start, end_s=end, frames=[f['frame_index'] for f in frames])
        return parts, frames

    def example(self, candidate, stage):
        # Fixed source ordering. Selection never uses a target result or label.
        messages=[];seen=set()
        library=self.packet.get('agent_fewshot',{}).get('mode')=='one_plus_library' and len(self.demo_videos)>1
        for demo, video in self.demo_videos:
            event = next((e for e in demo['events'] if e['event_type']==candidate['event_type'] and
                          (e['event_type']!='action' or e.get('rubric_id')==candidate.get('rubric_id')) and
                          (e.get('action_result'),e.get('evidence_role'),tuple(e.get('compliance_issues',[]))) not in seen),None)
            if event is None:
                continue
            start, end = event['start_s'], event['end_s']
            if stage in ('start','end'):
                center = start if stage=='start' else end
                start, end = max(0,center-2), min(video.asset['duration_seconds'],center+2)
            seen.add((event.get('action_result'),event.get('evidence_role'),tuple(event.get('compliance_issues',[]))))
            count=8 if stage=='span' else 12
            parts, _ = video.inspect(start,end,count,'example_'+stage)
            parts = [{**part,'text':'EXAMPLE '+demo['demo_id']+' — '+part['text']} if part.get('type')=='text' else part
                     for part in parts]
            self.trace(stage='example', source=demo['demo_id'], event=event['event_id'], review_stage=stage)
            messages.extend([{'role':'user','content':[{'type':'text','text':'EXAMPLE, independent episode. '
                     'Observe the annotated '+stage+' of this event. Its timestamps never refer to TARGET.'},*parts]},
                    {'role':'assistant','content':json.dumps({'source_annotation':event,
                      'annotation_scope':'Existing confirmed event interval/attributes only; no claim of an independently annotated transition bracket or exhaustive negative coverage.'},ensure_ascii=False)}])
            if not library or len(messages)>=4:
                return messages
        if messages:return messages
        self.trace(stage='example_missing', event_type=candidate['event_type'], rubric_id=candidate.get('rubric_id'))
        return []

    def search(self, captions):
        context = [{'type':'text','text':'TARGET timeline observations: '+json.dumps(captions,ensure_ascii=False)}]
        if self.overview:
            context.insert(0, {'type':'text','text':'INDEPENDENT EXAMPLE overview, not target evidence: '+self.overview})
        # Explicit independent event search uses native WorldMM episodic retrieval.
        queries=['successful and unsuccessful attempts for '+r for r in self.packet['output_contract']['rubric_ids']]
        queries+=['dangerous contact collision instability across the complete video',
                  'sustained stagnation no progress repeated failed attempts across the complete video']
        for query in queries:
            retrieved, _ = self.world.retrieve_from_episodic(query)
            context.append({'type':'text','text':'TARGET episodic search '+query+': '+str(retrieved)[:8000]})
            self.trace(stage='required_event_search',query=query)
        candidates = []
        used_tools = set()
        for turn in range(self.config['max_rounds']):
            result = self.ask([{'role':'system','content':CONTROL},
                               {'role':'user','content':[{'type':'text','text':task_rules(self.packet)},*context]}],'search')
            if 'events' in result:
                if not isinstance(result['events'],list):raise ValueError('events must be an array')
                candidates.extend(result['events'])
                self.trace(stage='candidate_proposal', events=result['events'], turn=turn)
                break
            tool = result.get('tool')
            try:
                tool_key = json.dumps({k:result.get(k) for k in ('tool','query','start_s','end_s')},sort_keys=True)
                if tool_key in used_tools:
                    self.trace(stage='duplicate_tool',tool=tool,request=result)
                    context.append({'type':'text','text':'Repeated tool request has no new evidence. Search budget is now closed; '
                                    'propose candidates using observed evidence and retain unresolved regions.'})
                    break
                used_tools.add(tool_key)
                if tool == 'inspect':
                    parts, _ = self.observe(result['start_s'],result['end_s'],8,'candidate_inspection','search')
                    context.extend(parts)
                elif tool in ('episodic','semantic'):
                    retrieved,_ = getattr(self.world,'retrieve_from_'+tool)(result['query'])
                    context.append({'type':'text','text':'TARGET '+tool+': '+str(retrieved)})
                elif tool == 'visual':
                    clips = self.world.visual_memory.retrieve(result['query'],top_k=2,as_context=False)
                    for clip in clips:
                        parts,_=self.observe(clip.clip_start_sec,clip.clip_end_sec,8,'visual_retrieval','search')
                        context.extend(parts)
                elif tool == 'finish':
                    break
                else:
                    raise ValueError('Unknown tool or missing events')
                self.trace(stage='tool',status='ok',tool=tool)
                # Keep at most the last two inspected windows' images in the
                # control request. Actual access history remains in tools.jsonl.
                image_count=sum(x.get('type')=='image' for x in context)
                if image_count>16:
                    drop=image_count-16;compact=[]
                    for x in context:
                        if x.get('type')=='image' and drop:drop-=1
                        else:compact.append(x)
                    context=compact
            except (ValueError,KeyError,TypeError) as exc:
                self.trace(stage='tool',status='error',error=str(exc),tool=tool)
                context.append({'type':'text','text':'Tool returned no new evidence: '+str(exc)})
        if not candidates:
            result=self.ask([{'role':'system','content':CONTROL}, {'role':'user','content':[
                {'type':'text','text':task_rules(self.packet)+' Propose candidate events now. Empty list allowed.'},*context]}],'candidates')
            candidates=result.get('events',[])
        return candidates, context

    def review(self, candidate, index):
        cid=f'c{index:03d}'
        duration=self.video.asset['duration_seconds']
        start,end=interval(candidate['start_s'],candidate['end_s'],duration)
        if candidate.get('event_type') not in ('action','danger','stagnation'):
            raise ValueError('Unknown candidate event type')
        if candidate['event_type']=='action' and candidate.get('rubric_id') not in self.packet['output_contract']['rubric_ids']:
            raise ValueError('Candidate uses an unknown rubric')
        checks=[]
        for stage in ('start','end'):
            center=start if stage=='start' else end
            accepted=None
            feedback = ''
            for refinement in range(3):
                radius=2*(2**refinement)
                parts,frames=self.observe(max(0,center-radius),min(duration,center+radius),12,stage,cid)
                instruction='Inspect TARGET '+stage+' transition. Choose one status: bracketed, truncated, uncertain. '
                instruction+='Start means the event changes from inactive to active; end means active to inactive. '
                instruction+='For an action, a door remaining open after motion stops is an outcome, not an ongoing attempt. '
                instruction+='Evaluate the attempt at the named rubric even if it fails; activity does not mean goal success. '
                instruction+='Frame IDs are original file indices, NOT row numbers or indices in an example. '
                instruction+='This request is ONLY for the '+stage+' boundary; do not answer the opposite boundary. '
                instruction+='For bracketed, before_s/after_s must be actual supplied timestamps, frame_ids must cite both endpoints, '
                instruction+='and event_active_before/event_active_after must describe their event activity as booleans. '
                instruction+='For truncated, cite file frame 0 (start) or the last file frame (end) and set event_in_progress_at_file_edge=true '
                instruction+='only when visibly already/still underway at that edge, explaining the visible facts. Merely seeing the file edge is insufficient. '
                instruction+='Complete valid JSON example for insufficient evidence: '+json.dumps({
                    'status':'uncertain','before_s':None,'after_s':None,'frame_ids':[],
                    'event_active_before':None,'event_active_after':None,'event_in_progress_at_file_edge':False,
                    'visible_change':'The supplied frames do not establish the transition.'})
                table=[{'frame_index':f['frame_index'],'seconds':f['seconds']} for f in frames]
                try:
                    result=self.ask([{'role':'system','content':instruction},*self.example(candidate,stage),
                        {'role':'user','content':[{'type':'text','text':'TARGET candidate '+json.dumps(candidate)+'. '+task_rules(self.packet)+
                        '\nONLY allowed TARGET frame references: '+json.dumps(table)+
                        '\nActual file edge frame for this '+stage+' check: '+str(0 if stage=='start' else len(self.video.timestamps)-1)+'\n'+feedback},*parts]}],stage,
                        validator=lambda r:boundary_error(r,frames,stage,len(self.video.timestamps)-1))
                    valid=result.get('status') in ('bracketed','truncated')
                    feedback='Previous window did not establish the transition; inspect the expanded window independently.'
                except ValueError as exc:
                    result={'status':'invalid','error':str(exc)};valid=False
                    feedback='Previous response rejected: '+str(exc)+'. Do not repeat unsupported references.'
                self.trace(candidate_id=cid,stage=stage,result=result,accepted=valid,refinement=refinement)
                if valid:
                    accepted=result;break
            if accepted is None:
                return None,{'start_s':start,'end_s':end,'reason':cid+' unresolved '+stage}
            checks.append(accepted)
            bound=accepted['after_s'] if accepted['status']=='bracketed' else (0 if stage=='start' else duration)
            if stage=='start':start=bound
            else:end=bound
        interval(start,end,duration)
        # Every core part is covered in source time; gaps between sampled frames remain auditable.
        summaries=[]
        for offset in range(math.ceil((end-start)/10)):
            a=start+offset*10;b=min(a+10,end)
            parts,frames=self.observe(max(0,a-1),min(duration,b+1),24,'span',cid)
            result=self.ask([{'role':'system','content':'Check TARGET interval belongs to a single complete attempt or sustained event. '
                'An action event is an ATTEMPT, not proof that its goal succeeded. Failed attempts, blocked movement, '
                'grasp failures and retries are valid action events. Mark a single failed attempt consistent when observed; '
                'do NOT reject it merely because the door stayed closed, the object did not move, or the goal was unmet. '
                'Reject only when no attempt/event of the proposed type occurred. Report outcome separately in observation. '
                'Truncated attempts at a genuine file edge remain valid. Complete means all available parts of this attempt were checked, '
                'not that the goal was completed successfully. '
                'Choose one status: consistent, split_required, uncertain, rejected. '
                'Complete JSON example for insufficient evidence: {"status":"uncertain","frame_ids":[],"observation":"The supplied frames do not establish a single event.","split_intervals":[]}. '
                'For consistent, cite real current TARGET frame indices and describe the visible event. '
                'If separate attempts were found, put proposed {"start_s":1.0,"end_s":2.0} ranges inside split_intervals. They require fresh boundary checks. '
                'Do not confuse repeated attempts with one long attempt. Report split_required when needed.'},
                *self.example(candidate,'span'),{'role':'user','content':[{'type':'text','text':task_rules(self.packet)+'\n'+json.dumps({'candidate':candidate,'refined_start_s':start,'refined_end_s':end,'core_range':[a,b],
                'allowed_target_frames':[{'frame_index':f['frame_index'],'seconds':f['seconds']} for f in frames]})},*parts]}],'span')
            ids={f['frame_index'] for f in frames}
            valid=result.get('status')=='consistent' and bool(result.get('frame_ids')) and all(type(i) is int and i in ids for i in result['frame_ids'])
            self.trace(candidate_id=cid,stage='span',core_range=[a,b],result=result,accepted=valid)
            if not valid:
                if result.get('status')=='split_required':
                    proposed=result.get('split_intervals',[])
                    if isinstance(proposed,list) and 2<=len(proposed)<=8:
                        for child in proposed:
                            ca,cb=interval(child['start_s'],child['end_s'],duration)
                            if not start<=ca<cb<=end:raise ValueError('Split child escapes reviewed parent')
                        for child in proposed:
                            self.pending.append({**candidate,**child,'parent_candidate_id':cid})
                return None,{'start_s':start,'end_s':end,'reason':cid+' '+str(result.get('status','invalid'))+' during span review'}
            summaries.append(result)
        event={**candidate,'event_id':cid,'start_s':start,'end_s':end}
        self.trace(candidate_id=cid,stage='confirmed',event=event,checks=checks,span_checks=summaries)
        return {'event':event,'observations':summaries},None
