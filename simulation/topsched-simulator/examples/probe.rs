//! Scratch probe (not to be kept): times a bundled scenario.
use std::time::Instant;
use topsched_simulator::scenario::Scenario;
use topsched_simulator::world::World;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let hours: u64 = args.get(2).and_then(|h| h.parse().ok()).unwrap_or(24);
    let mut scenario = Scenario::load(path).unwrap();
    scenario.horizon_ms = hours * 3_600_000;
    let t = Instant::now();
    let mut world = World::build(scenario).unwrap();
    eprintln!("built in {:?}", t.elapsed());
    let t = Instant::now();
    let mut last = Instant::now();
    let (mut sched_us, mut commit_us, mut seen_cycle, mut units) = (0u64, 0u64, 0u64, 0u64);
    let mut wake_ns = 0u128;
    loop {
        let t0 = Instant::now();
        let Some((at, ev)) = world.step().unwrap() else { break };
        if matches!(ev, topsched_simulator::events::SimEvent::EngineWake) {
            wake_ns += t0.elapsed().as_nanos();
            if t0.elapsed().as_millis() > 500 {
                let c = world.runtime.engine().status().last_cycle;
                eprintln!("SLOW wake at t={}ms took {:?} cycle={:?}", at, t0.elapsed(), c);
                let log = world.event_log.entries();
                for e in log.iter().rev().take(12).rev() {
                    let j = serde_json::to_string(e).unwrap();
                    eprintln!("   {}", &j[..j.len().min(700)]);
                }
            }
            if let Some(c) = world.runtime.engine().status().last_cycle {
                if c.number != seen_cycle {
                    seen_cycle = c.number;
                    sched_us += c.schedule_us;
                    commit_us += c.commit_us;
                    units += c.units as u64;
                }
            }
        }
        if last.elapsed().as_secs() >= 20 {
            last = Instant::now();
            let st = world.runtime.engine().status();
            let mut reasons = std::collections::BTreeMap::new();
            for (id, _) in world.runtime.engine().mirror().queues.pending() {
                let why = world.runtime.explain(id).map(|r| format!("{:?}/{}", r.kind, r.admission.unwrap_or_default())).unwrap_or_default();
                *reasons.entry(why).or_insert(0u32) += 1;
            }
            for (id, _) in world.runtime.engine().mirror().queues.pending() {
                if let Some(r) = world.runtime.explain(id) {
                    if r.admission.as_deref().is_some_and(|a| a.starts_with("admitted")) {
                        let spec = &world.runtime.engine().mirror().workloads[id];
                        eprintln!("    {} gpus={} kind={:?} reasons={:?} notes={:?}", id, spec.total_gpus(), spec.kind(),
                            r.top_reasons.iter().map(|x| format!("{:?}:{}x{}", x.code, x.detail, x.count)).collect::<Vec<_>>(), r.notes);
                    }
                }
            }
            eprintln!("  pending={} running={} free={} sched={}ms commit={}ms wake={}ms units={} log={} reasons={:?}",
                st.pending, st.running, st.free_gpus, sched_us / 1000, commit_us / 1000, wake_ns / 1_000_000, units, world.event_log.len(), reasons);
            eprintln!(
                "t={}s wall={:?} events={} steps={} cycles={} submitted={} completed={} pending_events={}",
                at / 1000, t.elapsed(), world.counters.events, world.counters.engine_steps,
                world.metrics.counters.cycles, world.metrics.counters.submitted,
                world.metrics.counters.completed, world.queue.len()
            );
        }
    }
    eprintln!("ran in {:?}", t.elapsed());
    eprintln!("{:?}", world.counters);
    eprintln!("{:?}", world.metrics.counters);
}
