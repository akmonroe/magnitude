//! Buffer contracts and the one placement rule.
//!
//! A contract states what each agent may do with a buffer. [`place`] turns
//! a buffer's contract and an executor's kinds into the kinds the buffer is
//! allocated from, from storage attributes alone: it never branches on a
//! backend, vendor, driver or model, and reads no rate. It runs when a
//! revision is built, and a backend runs it over its own kinds for the
//! storage it allocates for itself.

use crate::kind::{HostReads, KindMemory, KindReport, Reach};

/// What each agent may do with a buffer, which sets the kinds it may lie in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Contract {
    /// Device work reads and writes it in bulk; the host never touches it.
    DeviceOnly,
    /// The host only writes it, and device work reads it: graph inputs,
    /// flight rings, record tables.
    Upload,
    /// The host and device work read and write it in bulk: staging, a host
    /// tier, a bank the host writes in place, outputs the host reads.
    Shared,
    /// The host and device work load and store it a coherent word at a time:
    /// timelines, park and answer words, maps, directories.
    Words,
}

impl Contract {
    /// How many contracts there are.
    pub const COUNT: usize = 4;
    /// Every contract, in declaration order.
    pub const ALL: [Self; Self::COUNT] =
        [Self::DeviceOnly, Self::Upload, Self::Shared, Self::Words];
}

/// A device-local heap of at most this many bytes that the host maps is a
/// window onto the device's memory (a BAR without ReBAR), which counts as
/// host RAM.
pub const WINDOW_BYTES: u64 = 256 << 20;

/// On integrated GPUs whose BIOS leaves a tiny host-visible device-local
/// carve-out beside a much larger GTT heap (for example 512 MiB VRAM on Linux
/// Strix Halo with ~118 GiB GTT), carve-outs up to this size are treated like
/// [`WINDOW_BYTES`]: allocation prefers the GTT heap so expert banks are not
/// confined to the carve-out. Larger carve-outs (for example 8 GiB on a mobile
/// iGPU) stay device-first.
pub const INTEGRATED_SMALL_CARVEOUT_BYTES: u64 = 1 << 30;

/// Where `kind` lies, in the order the rule prefers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Lies {
    /// In the device's own memory.
    Own,
    /// In host RAM.
    Host,
    /// In a small window onto the device's memory, which counts as host RAM
    /// and is spent after it.
    Window,
}

/// Placement-wide heap context for integrated devices with multiple heaps.
struct PlacementContext {
    memory_is_host: bool,
    largest_non_device_local_heap_bytes: u64,
}

impl PlacementContext {
    fn of(kinds: &[KindReport], memory_is_host: bool) -> Self {
        let largest_non_device_local_heap_bytes = kinds
            .iter()
            .filter_map(|kind| match kind.memory {
                KindMemory::Heap {
                    device_local: false,
                    bytes,
                    ..
                } => Some(bytes),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        Self {
            memory_is_host,
            largest_non_device_local_heap_bytes,
        }
    }
}

fn lies(kind: &KindReport, ctx: &PlacementContext) -> Lies {
    match kind.memory {
        KindMemory::DeviceMemory => Lies::Own,
        KindMemory::HostRam => Lies::Host,
        KindMemory::Heap { device_local, bytes, .. } => {
            if !device_local {
                return Lies::Host;
            }
            if kind.reach == Reach::Device {
                return Lies::Own;
            }
            let small_bar = bytes <= WINDOW_BYTES;
            let small_carveout = ctx.memory_is_host
                && ctx.largest_non_device_local_heap_bytes > 0
                && bytes < ctx.largest_non_device_local_heap_bytes
                && bytes <= INTEGRATED_SMALL_CARVEOUT_BYTES;
            if small_bar || small_carveout {
                Lies::Window
            } else {
                Lies::Own
            }
        }
    }
}

/// Whether `kind` lies in a small host-visible device-local BAR window
/// (`Lies::Window`), which counts as host RAM rather than the device's own
/// memory.
pub(crate) fn is_window(kind: &KindReport) -> bool {
    lies(
        kind,
        &PlacementContext {
            memory_is_host: false,
            largest_non_device_local_heap_bytes: 0,
        },
    ) == Lies::Window
}

/// Whether the contract's agents reach `kind`'s bytes as it requires. A
/// `DeviceOnly` buffer of a device whose memory is its own lies in that
/// memory.
fn reachable(
    kind: &KindReport,
    memory_is_host: bool,
    contract: Contract,
    ctx: &PlacementContext,
) -> bool {
    match contract {
        Contract::DeviceOnly => memory_is_host || lies(kind, ctx) == Lies::Own,
        Contract::Upload => matches!(kind.reach, Reach::Mapped { .. }),
        Contract::Shared | Contract::Words => {
            kind.reach
                == (Reach::Mapped {
                    reads: HostReads::Cached,
                })
        }
    }
}

/// The identifiers of the kinds a buffer of `contract` is allocated from,
/// in order, among `kinds` of a device whose memory is the host's or its
/// own, on the heaps their memory names (none on another backend); an
/// allocation lands on the first with room. Empty when no kind is admitted.
///
/// 1. The least reach the contract needs: `DeviceOnly` takes kinds the host
///    cannot map first.
/// 2. The device's own memory first, then host RAM, then a small window.
/// 3. Ties keep the backend's order.
///
/// One kind is kept per memory: a device whose memory is its own has the
/// first, and one whose memory is the host's the first on each heap.
pub fn place(
    kinds: &[KindReport],
    memory_is_host: bool,
    contract: Contract,
) -> Vec<u32> {
    let ctx = PlacementContext::of(kinds, memory_is_host);
    let mut placed = kinds
        .iter()
        .filter(|kind| reachable(kind, memory_is_host, contract, &ctx))
        .collect::<Vec<_>>();
    placed.sort_by_key(|kind| {
        (
            contract == Contract::DeviceOnly && kind.reach != Reach::Device,
            lies(kind, &ctx),
        )
    });
    if !memory_is_host {
        placed.truncate(1);
    }
    let mut memories = Vec::new();
    placed.retain(|kind| {
        let memory = match kind.memory {
            KindMemory::Heap { index, .. } => Some(index),
            KindMemory::DeviceMemory | KindMemory::HostRam => None,
        };
        let first = !memories.contains(&memory);
        memories.push(memory);
        first
    });
    placed.into_iter().map(|kind| kind.id).collect()
}

/// Whether `executor` on `topology` mirrors `Region::Upload` from pinned host
/// memory into device-local VRAM (`Contract::DeviceOnly`) before GPU kernels
/// read it: discrete CUDA GPUs (`BackendName::Cuda` whose `DeviceOnly` storage
/// lies outside `HostRam`).
pub fn mirrors_upload_to_device(
    topology: &crate::DeviceTopology,
    executor: &crate::Executor,
) -> bool {
    if executor.backend() != seismic_lang::registry::BackendName::Cuda {
        return false;
    }
    let host_ram = topology.host_ram().id();
    !executor.paths(Contract::DeviceOnly).iter().any(|id| {
        topology
            .access_path(*id)
            .expect("placement belongs to its topology")
            .store()
            == host_ram
    })
}

#[cfg(test)]
mod tests {
    use super::{place, Contract, INTEGRATED_SMALL_CARVEOUT_BYTES};
    use crate::kind::{HostReads, KindMemory, KindReport, Reach};

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn heap_kind(id: u32, heap: usize, device_local: bool, bytes: u64, cached: bool) -> KindReport {
        KindReport {
            id,
            name: format!("type {id}"),
            reach: if device_local && !cached {
                Reach::Mapped {
                    reads: HostReads::Uncached,
                }
            } else {
                Reach::Mapped {
                    reads: HostReads::Cached,
                }
            },
            memory: KindMemory::Heap {
                index: heap,
                device_local,
                bytes,
            },
        }
    }

    /// Linux Strix Halo with a 512 MiB device-local carve-out and ~118 GiB GTT:
    /// unified expert banks must land on GTT first, not in the carve-out.
    #[test]
    fn tiny_integrated_carveout_prefers_gtt_for_upload() {
        let carveout = 512 * MIB;
        let gtt = 118 * GIB;
        let kinds = [
            heap_kind(0, 0, false, gtt, true),
            heap_kind(1, 1, true, carveout, false),
        ];
        assert!(carveout < gtt && carveout <= INTEGRATED_SMALL_CARVEOUT_BYTES);
        let upload = place(&kinds, true, Contract::Upload);
        assert_eq!(upload, vec![0, 1], "GTT heap first, carve-out fallback: {upload:?}");
    }

    /// An 8 GiB carve-out beside 44 GiB GTT stays device-first (mobile iGPU).
    #[test]
    fn moderate_integrated_carveout_stays_device_first_for_upload() {
        let carveout = 8 * GIB;
        let gtt = 44 * GIB;
        let kinds = [
            heap_kind(0, 0, false, gtt, true),
            heap_kind(1, 1, true, carveout, false),
        ];
        let upload = place(&kinds, true, Contract::Upload);
        assert_eq!(upload, vec![1, 0], "device-local carve-out first: {upload:?}");
    }
}
