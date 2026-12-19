//! Order-preserving chunked work for large imports.
//!
//! With `feature = "threaded"` (native only), chunks run on scoped workers spawned through the
//! panic-safe `std::thread::Builder::spawn_scoped`; if spawning fails, the calling thread does the
//! remaining work. Results always come back in chunk order, so reductions merged in that order
//! match a sequential fold. Without the feature (and on `wasm32`) everything runs inline.

/// Elements per job; small inputs stay on the calling thread.
pub(crate) const CHUNK: usize = 1 << 18;

/// Whether chunks can run on worker threads in this build.
pub(crate) const PARALLEL: bool = cfg!(all(feature = "threaded", not(target_arch = "wasm32")));

/// Applies `f(offset, chunk)` to consecutive `CHUNK`-sized pieces of `data` and returns the
/// per-chunk results in order (`None` only if a worker could not finish its job).
pub(crate) fn chunks_mut<T: Send, R: Send>(
    data: &mut [T],
    f: impl Fn(usize, &mut [T]) -> R + Sync,
) -> Vec<Option<R>> {
    let jobs: Vec<(usize, &mut [T])> = data
        .chunks_mut(CHUNK)
        .enumerate()
        .map(|(i, c)| (i.saturating_mul(CHUNK), c))
        .collect();
    run(jobs, |(offset, chunk)| f(offset, chunk))
}

/// Runs `work` over `jobs` (on scoped workers with `threaded`) and returns results in job order.
#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
pub(crate) fn run<J: Send, R: Send>(jobs: Vec<J>, work: impl Fn(J) -> R + Sync) -> Vec<Option<R>> {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    let n = jobs.len();
    if n <= 1 {
        return jobs.into_iter().map(|j| Some(work(j))).collect();
    }
    let threads = threads();
    if threads <= 1 {
        return jobs.into_iter().map(|j| Some(work(j))).collect();
    }
    let queue: Mutex<Vec<(usize, J)>> = Mutex::new(jobs.into_iter().enumerate().rev().collect());
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..n).map(|_| None).collect());
    let drain = || {
        loop {
            let next = lock(&queue).pop();
            let Some((idx, job)) = next else {
                break;
            };
            let out = work(job);
            if let Some(slot) = lock(&results).get_mut(idx) {
                *slot = Some(out);
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(n) {
            if std::thread::Builder::new()
                .spawn_scoped(scope, drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
    results.into_inner().unwrap_or_else(PoisonError::into_inner)
}

/// Worker threads available to this process, read once: on Linux,
/// `std::thread::available_parallelism` reads cgroup files on every call, which costs tens of
/// microseconds and dominated imports of assemblies with thousands of small meshes.
#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
pub(crate) fn threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get))
}

/// Runs `work` over `jobs` inline and returns results in job order.
#[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
pub(crate) fn run<J, R>(jobs: Vec<J>, work: impl Fn(J) -> R) -> Vec<Option<R>> {
    jobs.into_iter().map(|j| Some(work(j))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_come_back_in_chunk_order() {
        let mut data: Vec<u32> = (0..(CHUNK as u32 * 5 + 17)).collect();
        let sums = chunks_mut(&mut data, |offset, chunk| {
            for v in chunk.iter_mut() {
                *v = v.wrapping_mul(3);
            }
            (offset, chunk.len())
        });
        let mut expected = 0usize;
        for r in sums {
            let (offset, len) = r.unwrap();
            assert_eq!(offset, expected);
            expected += len;
        }
        assert_eq!(expected, data.len());
        assert!(
            data.iter()
                .enumerate()
                .all(|(i, &v)| v == (i as u32).wrapping_mul(3))
        );
    }
}
