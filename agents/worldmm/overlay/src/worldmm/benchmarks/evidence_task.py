"""Evidence localization using WorldMM memories and explicit video-time tools."""

import bisect
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .pbench_worker import inside, write

DECISION_PROMPT = '''Use WorldMM memory and video inspection to find complete task-relevant
attempts, danger, and stagnation intervals. Search all required goals, including
unsuccessful attempts. Memory descriptions are generated observations, not ground
truth. You can search episodic, semantic, or visual memory, or inspect a range of
the original video. Each inspection supplies frames with actual file timestamps.
Use inspections to examine candidate starts/ends, distinguish retries, and check
continuous states across memory windows. Do not use window edges as event edges.
Return one JSON object with tool and arguments:
{"tool":"episodic","query":"..."}, {"tool":"semantic","query":"..."},
{"tool":"visual","query":"..."}, or
{"tool":"inspect","start_s":0.0,"end_s":1.0}.
When enough evidence has been collected use {"tool":"finish"}.
No other keys or reasoning text are needed. All seconds refer to the supplied
complete video, starting at zero. Missing evidence must remain uncertainty.'''

FINAL_PROMPT = '''Return the single final JSON answer required by the public task.
Use the supplied task rules and output contract. Report complete attempts and
continuous state intervals in video seconds, not just key moments. Use the actual
timestamps attached to inspected frames. Do not infer exact boundaries from coarse
memory windows. State uninspected or uncertain ranges in coverage_notes. No answer
choices, markdown fences, alternative answers, or numeric robot scores.'''


def sample_indices(timestamps, start, end, count):
    if (type(start) not in (int, float) or type(end) not in (int, float) or
            not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end):
        raise ValueError("Invalid half-open inspection interval")
    lo, hi = bisect.bisect_left(timestamps, start), bisect.bisect_left(timestamps, end)
    if lo >= hi:
        raise ValueError("No frames inside requested interval")
    n = min(count, hi - lo)
    return sorted({lo + round(i * (hi - lo - 1) / max(1, n - 1)) for i in range(n)})


class VideoEvidence:
    def __init__(self, path, asset, output):
        from decord import VideoReader, cpu
        self.path, self.asset, self.output = path, asset, output
        # Read actual presentation timestamps from the container packet index.
        # The old frame probe decoded every full demonstration again (120 s limit).
        # Cross-check the index against the decoder; never synthesize time from FPS.
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "packet=pts_time", "-of", "json", str(path)],
                               capture_output=True, check=True, timeout=120)
        frames = json.loads(probe.stdout)["packets"]
        times = sorted(float(f['pts_time']) for f in frames)
        if not times or any(not math.isfinite(t) for t in times) or len(set(times)) != len(times):
            raise ValueError('Missing, nonfinite or duplicate presentation timestamps')
        self.timestamps = [t - times[0] for t in times]
        self.reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        if len(self.reader) != len(times) or len(times) != asset["frame_count"]:
            raise ValueError("Decoder and declared frame counts disagree")
        if self.timestamps != sorted(self.timestamps):
            raise ValueError("Nonmonotonic video presentation timestamps")
        decoder_times = self.reader.get_frame_timestamp(list(range(len(self.reader))))[:, 0]
        decoder_times = decoder_times - decoder_times[0]
        if any(abs(float(a)-b)>0.0001 for a,b in zip(decoder_times,self.timestamps)):
            raise ValueError('Packet presentation timestamps disagree with decoder frame order')
        self.accesses = 0

    def inspect(self, start, end, count, purpose):
        from PIL import Image
        if end > self.asset["duration_seconds"]:
            raise ValueError("Inspection outside complete video")
        indices = sample_indices(self.timestamps, start, end, count)
        self.accesses += 1
        parts, samples = [], []
        for idx in indices:
            frame = Image.fromarray(self.reader[idx].asnumpy())
            relative = f"frames/{idx:08d}.png"
            target = self.output / relative
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                frame.save(target)
            seconds = self.timestamps[idx]
            parts.extend([{"type": "text", "text": f"Video frame {idx} at {seconds:.6f} seconds:"},
                          {"type": "image", "image": frame}])
            samples.append({"frame_index": idx, "seconds": seconds, "file": relative})
        trace = {"tool": "inspect", "purpose": purpose, "start_s": start, "end_s": end,
                 "asset_sha256": self.asset["sha256"], "frames": samples}
        with (self.output / "tools.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(trace) + "\n")
        return parts, samples

    def embedding_frames(self, start, end, count):
        parts, samples = self.inspect(start, end, count, "visual_embedding")
        frames = [part["image"] for part in parts if part["type"] == "image"]
        return {"video": frames, "sample_fps": len(frames) / (end - start)}, {
            "start_s": start, "end_s": end, "source_frames": samples,
            "requested_frames": count, "encoder_frames": 2 * math.ceil(len(frames) / 2),
            "padding": "VLM2Vec repeats the last frame to an even count; no extra source coverage"}


def build_memories(video, output, model, config):
    from worldmm.embedding import EmbeddingModel
    from worldmm.memory import WorldMemory
    from worldmm.memory.episodic.gen_multiscale import gen_multiscale
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "preprocess"))
    from episodic_memory.generate_fine_caption import SYSTEM_PROMPT, Segment, build_caption_entry
    from build_memory import run_episodic, run_semantic

    started = time.monotonic()
    caption_dir = output / "captions" / "current"
    caption_dir.mkdir(parents=True)
    captions = []
    duration, window = video.asset["duration_seconds"], config["caption_window_s"]
    for idx in range(math.ceil(duration / window)):
        start, end = float(idx * window), min(float((idx + 1) * window), duration)
        parts, _ = video.inspect(start, end, config["frames_per_window"], "memory_caption")
        caption = model.generate([{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": [
                                      {"type": "text", "text": f"Window [{start}, {end}) seconds. No audio or transcript."},
                                      *parts]}])
        entry = build_caption_entry(Segment(start, end, []), video.path, caption)
        entry.update(start_sec=start, end_sec=end, clip_id=f"clip-{idx}")
        entry["text"] = f"[Exact source seconds {start:.6f} to {end:.6f}] " + caption
        captions.append(entry)
    write(caption_dir / "10sec.json", captions)
    gen_multiscale(str(caption_dir / "10sec.json"), str(caption_dir), model,
                   windows=[30, 180, 600], granularity_names=["30sec", "3min", "10min"], perspective="general")
    model.check()
    embedding = EmbeddingModel(device="cuda")
    metadata = output / "metadata"
    run_episodic(["current"], str(caption_dir.parent), str(metadata), model.model_name, model)
    model.check()
    run_semantic(["current"], str(caption_dir.parent), str(metadata), model.model_name, model, embedding)
    model.check()
    world = WorldMemory(embedding, model, model, episodic_granularities=["10sec", "30sec", "3min", "10min"],
                        episodic_cache_root=str(output / "hipporag"))
    world.load_episodic_captions(caption_data={
        p.stem: json.loads(p.read_bytes()) for p in sorted(caption_dir.glob("*.json"))})
    semantic = metadata / "semantic_memory/current" / f"semantic_consolidation_results_{model.model_name}.json"
    if not semantic.exists():
        raise ValueError("Required semantic memory missing")
    world.load_semantic_triples(file_path=str(semantic))
    embedding_windows = []
    for entry in captions:
        frames, provenance = video.embedding_frames(entry["start_sec"], entry["end_sec"],
                                                    config["frames_per_window"])
        features = embedding.encode_video([frames], nframes=config["frames_per_window"])
        embedding_windows.append(provenance)
        world.visual_memory.embedding_lookup[entry["clip_id"]] = features[0]
    write(output / "visual-embedding-windows.json", embedding_windows)
    world.load_visual_clips(clips_data=captions)
    world.index(123595999)
    model.check()
    write(output / "memory-summary.json", {"profile": config["memory_profile"],
          "caption_windows": len(captions), "elapsed_s": time.monotonic() - started,
          "model_calls": model.calls, "visual_embedding_frames_per_window": config["frames_per_window"],
          "cache": "cold", "time_origin": "complete_video_seconds"})
    return world, captions


def evidence_task(packet, contracts, input_root, output, model, config):
    asset = packet["assets"][0]
    video = VideoEvidence(inside(input_root, asset["path"]), asset, output)
    world, captions = build_memories(video, output, model, config)
    task = packet["prompt"] + "\nOUTPUT CONTRACT\n" + json.dumps({
        "question": packet["output_contract"], "definitions": contracts})
    if (input_root / "task-prompt.txt").is_file():
        task = (input_root / "task-prompt.txt").read_text(encoding="utf-8")
    if config.get('controller', 'legacy') != 'legacy':
        try:
            return revised_task(packet, task, input_root, output, model, config, video, world, captions)
        finally:
            world.cleanup()
    context = [{"type": "text", "text": "Generated full-timeline memory:\n" + json.dumps([
        {k: c[k] for k in ("start_sec", "end_sec", "text")} for c in captions])}]
    model.stage = "search"
    try:
        for turn in range(config["max_rounds"]):
            decision_raw = model.generate([{"role": "system", "content": DECISION_PROMPT},
                                           {"role": "user", "content": [{"type": "text", "text": task}, *context]}])
            try:
                decision = json.loads(decision_raw)
                tool = decision["tool"]
                context.append({"type": "text", "text": "Executed tool request: " + json.dumps(decision)})
                if tool == "finish":
                    with (output / "tools.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"round": turn + 1, "tool": tool, "status": "ok"}) + "\n")
                    break
                if tool == "inspect":
                    parts, _ = video.inspect(decision["start_s"], decision["end_s"],
                                             config["frames_per_window"], "boundary_review")
                    context.extend(parts)
                elif tool in ("episodic", "semantic"):
                    retrieved, _ = getattr(world, f"retrieve_from_{tool}")(decision["query"])
                    context.append({"type": "text", "text": f"{tool} retrieval:\n{retrieved}"})
                elif tool == "visual":
                    clips = world.visual_memory.retrieve(decision["query"], top_k=2, as_context=False)
                    for clip in clips:
                        parts, _ = video.inspect(clip.clip_start_sec, clip.clip_end_sec,
                                                 config["frames_per_window"], "visual_retrieval")
                        context.extend(parts)
                else:
                    raise ValueError("Unknown evidence tool")
                model.check()
                trace = {"round": turn + 1, "tool": tool, "arguments": decision, "status": "ok"}
            except (ValueError, TypeError, KeyError) as exc:
                trace = {"round": turn + 1, "status": "tool_error", "error_type": type(exc).__name__}
                context.append({"type": "text", "text": "Previous tool request was invalid; no evidence returned."})
            with (output / "tools.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(trace) + "\n")
        model.stage = "final"
        return model.generate([{"role": "system", "content": FINAL_PROMPT},
                               {"role": "user", "content": [{"type": "text", "text": task}, *context]}],
                              max_new_tokens=config["final_max_tokens"])
    finally:
        world.cleanup()


def assemble_confirmed_answer(raw, confirmed, notes, output):
    """Attach controller-owned identity/bounds; never consult reference labels."""
    from .event_review import extract_object
    (output/'final-model-raw.txt').write_text(raw, encoding='utf-8')
    parsed = extract_object(raw)
    expected = {c['event']['event_id']:c['event'] for c in confirmed}
    actual = parsed.get('events', [])
    if (not isinstance(actual, list) or any(not isinstance(e,dict) for e in actual)
            or len(actual)!=len(expected)
            or any(not isinstance(e.get('event_id'),str) for e in actual)
            or {e['event_id'] for e in actual}!=set(expected)):
        raise ValueError('Final attributes must map unambiguously to confirmed event IDs')
    changes = []
    for event in actual:
        original = expected[event['event_id']]
        for key in ('event_type','rubric_id','start_s','end_s'):
            value = original.get(key)
            if key not in event or event[key] != value:
                changes.append({'event_id':event['event_id'],'field':key,
                                'model_present':key in event,'model_value':event.get(key),
                                'controller_value':value})
            event[key] = value
    existing_notes = parsed.setdefault('coverage_notes', [])
    if not isinstance(existing_notes,list):
        raise ValueError('coverage_notes must be a list')
    for note in notes:
        if note not in existing_notes: existing_notes.append(note)
    write(output/'final-assembly.json', {'version':1,'source':'confirmed-candidates.json',
          'raw_model_file':'final-model-raw.txt','controller_fields':changes,
          'policy':'Controller owns confirmed event identity and bounds; model attributes are preserved.'})
    return json.dumps(parsed, ensure_ascii=False, allow_nan=False)


def revised_task(packet, task, input_root, output, model, config, video, world, captions):
    from .event_review import Controller, extract_object
    demo_videos=[]
    for demo in packet.get('agent_demonstrations',[]):
        directory=output/'examples'/demo['demo_id']
        directory.mkdir(parents=True)
        demo_videos.append((demo,VideoEvidence(inside(input_root,demo['asset']['path']),demo['asset'],directory)))
    controller=Controller(video,world,model,output,config,packet,demo_videos)
    # Only the primary complete episode supplies the overview. Supplements are
    # loaded by the matching event type/rubric during visual review.
    if demo_videos:
        demo,demo_video=demo_videos[0]
        parts,_=demo_video.inspect(0,demo_video.asset['duration_seconds'],16,'example_overview')
        model.stage='example_overview'
        overview=model.generate([{'role':'system','content':'Describe the independent EXAMPLE task sequence using supplied annotations. '
                         'Do not infer unannotated negatives or invent target observations.'},
                         {'role':'user','content':[{'type':'text','text':json.dumps(demo['events'],ensure_ascii=False)},*parts]}])
        controller.trace(stage='example_overview',summary=overview)
        controller.overview=overview
    candidates,context=controller.search([{k:c[k] for k in ('start_sec','end_sec','text')} for c in captions])
    if config['controller']=='tool_fix':
        model.stage='final'
        return model.generate([{'role':'system','content':FINAL_PROMPT},
                  {'role':'user','content':[{'type':'text','text':task},*context,
                  {'type':'text','text':'Proposed events: '+json.dumps(candidates)}]}],max_new_tokens=config['final_max_tokens'])
    confirmed=[];notes=[]
    seen=set();queue=list(candidates);i=0
    while queue:
        candidate=queue.pop(0)
        key=json.dumps({k:candidate.get(k) for k in ('event_type','rubric_id','start_s','end_s')},sort_keys=True)
        if key in seen:
            controller.trace(stage='duplicate_candidate',candidate=candidate)
            continue
        seen.add(key)
        try:
            item,note=controller.review(candidate,i)
            if item:confirmed.append(item)
            if note:notes.append(note)
        except (ValueError,KeyError,TypeError) as exc:
            controller.trace(stage='candidate_invalid',candidate=candidate,error=str(exc))
            notes.append({'start_s':0,'end_s':video.asset['duration_seconds'],'reason':f'Candidate {i} unresolved: {exc}'})
        queue.extend(controller.pending);controller.pending=[];i+=1
    write(output/'confirmed-candidates.json',{'events':confirmed,'coverage_notes':notes})
    final_messages=[{'role':'system','content':FINAL_PROMPT+' Only emit confirmed candidate events. '
        'Preserve their event_id, event_type, rubric_id, start_s and end_s exactly. '
        'Determine attributes from the supplied visual-review observations. Do not add events or revise intervals. '
        'Retain all supplied unresolved coverage notes.'}]
    if demo_videos:
        demo=demo_videos[0][0]
        example_events=[]
        for e in demo['events']:
            example_events.append({**e,'compliance_assessment':'unknown','actual_object':None,
                'actual_source':None,'actual_target':None,'evidence_views':[],
                'evidence_description':'Existing confirmed source event annotation; detailed visual explanation and specific camera attribution have not been independently annotated.'})
        example_answer={'events':example_events,'rubric_summary':[{'rubric_id':r,'conclusion':'unknown',
            'event_ids':[e['event_id'] for e in example_events if e.get('rubric_id')==r]} for r in packet['output_contract']['rubric_ids']],
            'coverage_notes':[{'start_s':0,'end_s':demo['asset']['duration_seconds'],
                'reason':'Annotated intervals only. Unannotated regions have not been confirmed event-free; summary completeness is unknown.'}]}
        final_messages.extend([{'role':'user','content':'EXAMPLE, independent episode. Format these existing annotations; unknown auxiliary facts must remain unknown.'},
                               {'role':'assistant','content':json.dumps(example_answer,ensure_ascii=False)}])
    final_messages.append({'role':'user','content':task+'\nCONFIRMED TARGET CANDIDATES\n'+json.dumps(confirmed,ensure_ascii=False)+
                           '\nUNRESOLVED COVERAGE\n'+json.dumps(notes,ensure_ascii=False)})
    model.stage='final'
    raw=model.generate(final_messages,max_new_tokens=config['final_max_tokens'])
    return assemble_confirmed_answer(raw, confirmed, notes, output)
