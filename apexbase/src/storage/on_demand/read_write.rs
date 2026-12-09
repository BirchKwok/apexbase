// Insert, delete, read_row_by_id, column management, save, persist

use std::sync::RwLock as StdRwLock;

static PENDING_DELETES: StdRwLock<Option<HashMap<PathBuf, Vec<u8>>>> = StdRwLock::new(None);

fn global_pending_deletes() -> &'static StdRwLock<Option<HashMap<PathBuf, Vec<u8>>>> {
    let mut guard = PENDING_DELETES.write().unwrap();
    if guard.is_none() {
        *guard = Some(HashMap::new());
    }
    drop(guard);
    &PENDING_DELETES
}

#[cfg(unix)]
fn pending_delete_matches_file(path: &std::path::Path, dev_id: u64, ino_id: u64) -> bool {
    use std::os::unix::fs::MetadataExt;

    std::fs::metadata(path)
        .map(|metadata| metadata.dev() == dev_id && metadata.ino() == ino_id)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn pending_delete_matches_file(_: &std::path::Path, _: u64, _: u64) -> bool {
    // Deferred deletes are only produced by the Unix fast path. Reject any
    // process-local entry on other platforms instead of applying Unix file IDs.
    false
}

/// Apply pending delete state from global map to file on disk.
/// Called on fresh open so reads see the latest state.
/// Returns Ok(()) even if no pending state exists.
pub fn apply_pending_deletes(path: &std::path::Path) -> io::Result<()> {
    // Applying the state writes deletion vectors, the footer and the active row
    // count into the base file, so it is a base-file mutation like any rewrite
    // and takes the same per-table lock. Without it a reader that opened the
    // table could publish the recorded (older) footer while another thread was
    // appending to it.
    let _rewrite_guard = crate::storage::table_save_lock::rewrite_lock(path);
    let buf = {
        let pending = global_pending_deletes().read().unwrap();
        pending.as_ref().and_then(|m| m.get(path).cloned())
    };
    let buf = match buf {
        Some(b) => b,
        None => return Ok(()),
    };
    // Parse pending format: "APXP"[dev:u64][ino:u64][len:u64][modified:u64][rg_count:u32]
    // [(rg_i:u32, offset:u64, len:u32, del_bytes)...][footer_off:u64][footer_len:u32][footer_bytes...]
    //
    // The guard has to cover the fixed header (4 + 4*8 + 4 = 40 bytes): it used
    // to check only 24 and then read `buf[28..36]`, so a shorter entry (a 29-byte
    // one was seen from a reader thread) panicked with "range end index 36 out
    // of range for slice of length 29" instead of being ignored.
    const PENDING_FIXED_HEADER: usize = 40;
    if buf.len() < PENDING_FIXED_HEADER || &buf[0..4] != b"APXP" {
        return Ok(());
    }
    let dev_id = u64::from_le_bytes(buf[4..12].try_into().unwrap());
    let ino_id = u64::from_le_bytes(buf[12..20].try_into().unwrap());
    let recorded_len = u64::from_le_bytes(buf[20..28].try_into().unwrap());
    let recorded_modified = u64::from_le_bytes(buf[28..36].try_into().unwrap());
    // The deferred delete state belongs to one specific file incarnation. If the
    // file was deleted and recreated at the same path (drop_if_exists, external
    // temp-dir cleanup), the recorded offsets and footer no longer describe the
    // current file; applying them would corrupt the fresh file with stale
    // deletion vectors. Discard the stale entry instead.
    //
    // The same check covers a file that merely *changed* since the state was
    // deferred — most importantly an append by another writer, which publishes a
    // new footer at a new offset. The recorded footer is a snapshot of the older
    // file, so writing it back would resurrect the deleted rows and orphan the
    // rows appended since the snapshot.
    let current = std::fs::metadata(path)
        .map(|meta| {
            (
                meta.len(),
                meta.modified()
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
                    .duration_since(std::time::SystemTime::UNIX_EPOCH)
                    .map(|since| since.as_nanos() as u64)
                    .unwrap_or(0),
            )
        })
        .unwrap_or((0, 0));
    if !pending_delete_matches_file(path, dev_id, ino_id)
        || current.0 != recorded_len
        || current.1 != recorded_modified
    {
        global_pending_deletes()
            .write()
            .unwrap()
            .as_mut()
            .map(|m| m.remove(path));
        return Ok(());
    }
    let mut pos = 36;
    let rg_count = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut rg_writes: Vec<(usize, u64, Vec<u8>)> = Vec::new();
    for _ in 0..rg_count {
        if pos + 12 > buf.len() {
            break;
        }
        let rg_i = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let offset = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > buf.len() {
            break;
        }
        rg_writes.push((rg_i, offset, buf[pos..pos + len].to_vec()));
        pos += len;
    }
    if pos + 12 > buf.len() {
        return Ok(());
    }
    let footer_offset = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
    pos += 8;
    let footer_len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + footer_len > buf.len() {
        return Ok(());
    }

    let footer_bytes = &buf[pos..pos + footer_len];
    // Write deletion vectors, footer, and active row count to disk.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)?;
    for (_rg_i, offset, del_bytes) in &rg_writes {
        file.seek(SeekFrom::Start(*offset))?;
        file.write_all(del_bytes)?;
    }
    file.seek(SeekFrom::Start(footer_offset))?;
    file.write_all(footer_bytes)?;
    if let Ok(footer) = V4Footer::from_bytes(footer_bytes) {
        let active_rows: u64 = footer
            .row_groups
            .iter()
            .map(|rg| rg.row_count.saturating_sub(rg.deletion_count) as u64)
            .sum();
        let mut header_bytes = [0u8; HEADER_SIZE];
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut header_bytes)?;
        let mut header = OnDemandHeader::from_bytes(&header_bytes)?;
        header.row_count = active_rows;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header.to_bytes())?;
    }
    file.flush()?;
    // Remove from global map after checkpoint
    global_pending_deletes()
        .write()
        .unwrap()
        .as_mut()
        .map(|m| m.remove(path));
    Ok(())
}

/// Drop deferred-delete state for every table under *dir*.
///
/// Called when a database directory is wiped and recreated (drop_if_exists):
/// the pending state was recorded for the old files and must not be applied to
/// fresh files created at the same paths.
pub fn clear_pending_deletes_for_dir(dir: &std::path::Path) {
    global_pending_deletes()
        .write()
        .unwrap()
        .as_mut()
        .map(|m| m.retain(|path, _| !path.starts_with(dir)));
}

/// True when any row in `start..end` is flagged NULL in `nulls[col_idx]`.
fn null_bitmap_any_set(nulls: &[Vec<u8>], col_idx: usize, start: usize, end: usize) -> bool {
    let Some(bitmap) = nulls.get(col_idx) else {
        return false;
    };
    (start..end).any(|row| {
        bitmap
            .get(row / 8)
            .is_some_and(|byte| ((byte >> (row % 8)) & 1) != 0)
    })
}

/// Borrow `data[start..end]`, clamped to the slice.
#[inline]
fn slice_or_empty<T>(data: &[T], start: usize, end: usize) -> &[T] {
    let lo = start.min(data.len());
    let hi = end.min(data.len());
    if hi > lo {
        &data[lo..hi]
    } else {
        &[]
    }
}

/// Rows per parallel zone-map task. Below this the sequential pass is cheaper
/// than rayon's task overhead, so small appends keep the old path.
const ZONE_MAP_PAR_MIN_ROWS: usize = 8_192;
/// Values per parallel task inside one large string chunk.
const ZONE_MAP_PAR_MIN_VALUES: usize = 16_384;
/// Number of ways a large string chunk's value scan is split.
const ZONE_MAP_PAR_PARTS: usize = 4;

/// Partial zone ranges of a chunk of string values.
#[derive(Clone, Copy)]
struct StringRange {
    min: i64,
    max: i64,
    values: usize,
}

impl StringRange {
    const EMPTY: Self = Self {
        min: i64::MAX,
        max: i64::MIN,
        values: 0,
    };

    fn merge(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            values: self.values + other.values,
        }
    }
}

/// Split `lo..hi` into the ranges one parallel scan works on.
fn zone_scan_ranges(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let count = hi.saturating_sub(lo);
    if count < ZONE_MAP_PAR_MIN_VALUES {
        return vec![(lo, hi)];
    }
    let step = count.div_ceil(ZONE_MAP_PAR_PARTS);
    (lo..hi)
        .step_by(step)
        .map(|start| (start, (start + step).min(hi)))
        .collect()
}

/// Byte-length range and first-eight value range of `offsets[lo..hi]` values,
/// split across threads for large chunks. The write path pays this scan per
/// value of every string column, so it is the append-time cost of the string
/// zone maps.
fn string_zone_data(offsets: &[u64], data: &[u8], lo: usize, hi: usize) -> (StringRange, StringRange) {
    use rayon::prelude::*;
    let ranges = zone_scan_ranges(lo, hi);
    let scan = |&(start, end): &(usize, usize)| {
        let (mut lengths, mut keys) = (StringRange::EMPTY, StringRange::EMPTY);
        for i in start..end {
            let value = &data[offsets[i] as usize..offsets[i + 1] as usize];
            let len = value.len() as i64;
            lengths.min = lengths.min.min(len);
            lengths.max = lengths.max.max(len);
            let key = string_prefix_key(value);
            keys.min = keys.min.min(key);
            keys.max = keys.max.max(key);
            lengths.values += 1;
            keys.values += 1;
        }
        (lengths, keys)
    };
    if ranges.len() == 1 {
        return scan(&ranges[0]);
    }
    ranges
        .par_iter()
        .map(scan)
        .reduce(
            || (StringRange::EMPTY, StringRange::EMPTY),
            |left, right| (left.0.merge(right.0), left.1.merge(right.1)),
        )
}

/// Second-eight tail range of `offsets[lo..hi]` values. Only computed for a
/// chunk whose value range is degenerate (every value shares its first eight
/// bytes), so the common case never pays for it.
fn string_tail_data(offsets: &[u64], data: &[u8], lo: usize, hi: usize) -> StringRange {
    use rayon::prelude::*;
    let ranges = zone_scan_ranges(lo, hi);
    let scan = |&(start, end): &(usize, usize)| {
        let mut tails = StringRange::EMPTY;
        for i in start..end {
            let value = &data[offsets[i] as usize..offsets[i + 1] as usize];
            let tail = string_tail_key(value);
            tails.min = tails.min.min(tail);
            tails.max = tails.max.max(tail);
            tails.values += 1;
        }
        tails
    };
    if ranges.len() == 1 {
        return scan(&ranges[0]);
    }
    ranges
        .par_iter()
        .map(scan)
        .reduce(|| StringRange::EMPTY, StringRange::merge)
}

/// Push the zone-map entries of one string column chunk.
///
/// Entry order is a compatibility contract: the byte-length range comes first
/// because readers that predate the value-range flags resolve a column's zone by
/// its first non-float entry and must keep seeing the legacy length meaning. The
/// first-eight value range follows, then the second-eight tail range when it
/// carries information. A scan prunes the row group when any entry proves that
/// no candidate value can appear in it.
fn push_string_zone_entries(
    zone_maps: &mut Vec<RgColumnZoneMap>,
    col_idx: usize,
    has_nulls: bool,
    offsets: &[u64],
    data: &[u8],
    lo: usize,
    hi: usize,
) {
    let (lengths, keys) = string_zone_data(offsets, data, lo, hi);
    if lengths.values == 0 {
        return;
    }
    zone_maps.push(RgColumnZoneMap {
        col_idx: col_idx as u16,
        min_bits: lengths.min,
        max_bits: lengths.max,
        has_nulls,
        is_float: false,
        is_string_prefix: false,
        is_string_tail: false,
    });
    zone_maps.push(RgColumnZoneMap {
        col_idx: col_idx as u16,
        min_bits: keys.min,
        max_bits: keys.max,
        has_nulls,
        is_float: false,
        is_string_prefix: true,
        is_string_tail: false,
    });
    // The tail range only adds information when every value shares its first
    // eight bytes (otherwise the value range already separates them) and the
    // tails are not constant; writing it otherwise would cost footer bytes and a
    // reader check on every scan for nothing.
    if keys.min == keys.max {
        let tails = string_tail_data(offsets, data, lo, hi);
        if tails.min != tails.max {
            zone_maps.push(RgColumnZoneMap {
                col_idx: col_idx as u16,
                min_bits: tails.min,
                max_bits: tails.max,
                has_nulls,
                is_float: false,
                is_string_prefix: false,
                is_string_tail: true,
            });
        }
    }
}

/// Zone-map entries of one column chunk.
///
/// Numeric columns record min/max; string columns record the byte-length range,
/// the first-eight value range and (when informative) the second-eight tail
/// range; Bool columns record their observed bit range.
///
/// `has_nulls` is persisted from the real null bitmap rather than hardcoded.
/// Readers treat a present zone-map entry as authoritative for NULL presence
/// (they skip re-scanning the bitmap), so a `false` entry on a column that does
/// hold NULLs makes them rank a placeholder value instead of ordering the NULL.
/// Writers without a null bitmap pass `None`, which stores `false` for every
/// entry just like the pre-zone-map code did.
fn column_zone_maps(
    column: &ColumnData,
    nulls: Option<&[Vec<u8>]>,
    col_idx: usize,
    start: usize,
    end: usize,
) -> Vec<RgColumnZoneMap> {
    let mut zone_maps: Vec<RgColumnZoneMap> = Vec::new();
    let has_nulls = nulls.is_some_and(|nulls| null_bitmap_any_set(nulls, col_idx, start, end));
    match column {
        ColumnData::Int64(data) => {
            let slice = slice_or_empty(data, start, end);
            if !slice.is_empty() {
                let (mut mn, mut mx) = (i64::MAX, i64::MIN);
                for &v in slice {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                zone_maps.push(RgColumnZoneMap {
                    col_idx: col_idx as u16,
                    min_bits: mn,
                    max_bits: mx,
                    has_nulls,
                    is_float: false,
                    is_string_prefix: false,
                    is_string_tail: false,
                });
            }
        }
        ColumnData::Float64(data) => {
            let slice = slice_or_empty(data, start, end);
            if !slice.is_empty() {
                let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
                for &v in slice {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                zone_maps.push(RgColumnZoneMap {
                    col_idx: col_idx as u16,
                    min_bits: mn.to_bits() as i64,
                    max_bits: mx.to_bits() as i64,
                    has_nulls,
                    is_float: true,
                    is_string_prefix: false,
                    is_string_tail: false,
                });
            }
        }
        ColumnData::String { offsets, data } => {
            let lo = start.min(offsets.len().saturating_sub(1));
            let hi = end.min(offsets.len().saturating_sub(1));
            if hi > lo {
                push_string_zone_entries(&mut zone_maps, col_idx, has_nulls, offsets, data, lo, hi);
            }
        }
        ColumnData::StringDict {
            dict_offsets,
            dict_data,
            ..
        } => {
            // Each Row Group carries its own dictionary, so the whole dict
            // belongs to this group: its value range covers every row.
            let hi = dict_offsets.len().saturating_sub(1);
            if hi > 0 {
                push_string_zone_entries(
                    &mut zone_maps,
                    col_idx,
                    has_nulls,
                    dict_offsets,
                    dict_data,
                    0,
                    hi,
                );
            }
        }
        ColumnData::Bool { data, len } => {
            // Packed bits: the zone carries the observed bit range as 0/1.
            // Deleting rows can only shrink the true range, and null rows
            // keep whatever bit they had, so the range stays a superset.
            if let Some((mn, mx)) = bool_bit_range(data, *len, start, end) {
                zone_maps.push(RgColumnZoneMap {
                    col_idx: col_idx as u16,
                    min_bits: mn,
                    max_bits: mx,
                    has_nulls,
                    is_float: false,
                    is_string_prefix: false,
                    is_string_tail: false,
                });
            }
        }
        _ => {}
    }
    zone_maps
}

/// Zone maps for the rows in `start..end` of `columns`.
///
/// Columns are independent, so a chunk large enough to matter computes them in
/// parallel; the write path therefore pays the string value scan on every core
/// instead of serially, and appends keep their pre-zone-map throughput. The
/// returned entries are in column order, which readers rely on when they resolve
/// a column's zone by its first non-float entry.
fn compute_rg_zone_maps(
    columns: &[ColumnData],
    nulls: &[Vec<u8>],
    start: usize,
    end: usize,
) -> Vec<RgColumnZoneMap> {
    let per_column = |columns: &[ColumnData]| -> Vec<Vec<RgColumnZoneMap>> {
        if end.saturating_sub(start) < ZONE_MAP_PAR_MIN_ROWS {
            return columns
                .iter()
                .enumerate()
                .map(|(col_idx, column)| {
                    column_zone_maps(column, Some(nulls), col_idx, start, end)
                })
                .collect();
        }
        use rayon::prelude::*;
        columns
            .par_iter()
            .enumerate()
            .map(|(col_idx, column)| column_zone_maps(column, Some(nulls), col_idx, start, end))
            .collect()
    };
    let mut parts = per_column(columns);
    parts.drain(..).flatten().collect()
}

/// Observed bit range of a packed `Bool` column slice, `false < true`.
///
/// `len` is the logical row count; the last byte may carry padding bits, which
/// are ignored. Returns `None` for an empty slice so no zone map is emitted.
pub(super) fn bool_bit_range(data: &[u8], len: usize, start: usize, end: usize) -> Option<(i64, i64)> {
    let lo = start.min(len);
    let hi = end.min(len);
    if hi <= lo {
        return None;
    }
    let (mut mn, mut mx) = (1i64, 0i64);
    for i in lo..hi {
        let bit = ((data[i / 8] >> (i % 8)) & 1) as i64;
        if bit < mn {
            mn = bit;
        }
        if bit > mx {
            mx = bit;
        }
    }
    Some((mn, mx))
}

/// One decoded cell of a fully decoded column as a row `Value`.
///
/// Shared by the compressed and uncompressed point-read fallbacks so every
/// physical encoding and column kind maps identically. They used to carry
/// separate, divergent matches: the compressed one only knew Int64/Float64/
/// String, so a dictionary-encoded string or a Bool column on a compressed row
/// group silently read back as NULL.
fn column_value_at(col_data: &ColumnData, local_idx: usize) -> crate::data::Value {
    use crate::data::Value;
    match col_data {
        ColumnData::Int64(v) => {
            if local_idx < v.len() {
                Value::Int64(v[local_idx])
            } else {
                Value::Null
            }
        }
        ColumnData::Float64(v) => {
            if local_idx < v.len() {
                Value::Float64(v[local_idx])
            } else {
                Value::Null
            }
        }
        ColumnData::Bool { data, len } => {
            if local_idx < *len {
                Value::Bool((data[local_idx / 8] >> (local_idx % 8)) & 1 == 1)
            } else {
                Value::Null
            }
        }
        ColumnData::String { offsets, data } => {
            let count = offsets.len().saturating_sub(1);
            if local_idx < count {
                let s = offsets[local_idx] as usize;
                let e = offsets[local_idx + 1] as usize;
                Value::String(std::str::from_utf8(&data[s..e]).unwrap_or("").to_string())
            } else {
                Value::Null
            }
        }
        ColumnData::Binary { offsets, data } => {
            let count = offsets.len().saturating_sub(1);
            if local_idx < count {
                let s = offsets[local_idx] as usize;
                let e = offsets[local_idx + 1] as usize;
                Value::Binary(data[s..e].to_vec())
            } else {
                Value::Null
            }
        }
        // Vector columns are returned as their raw row bytes, exactly like the
        // Python binding's `ColumnValue::FixedList` -> bytes conversion. The
        // fixed stride is the column's dimension, so the row slice is exact.
        ColumnData::FixedList { data, dim } => {
            if *dim == 0 {
                return Value::Null;
            }
            let stride = *dim as usize * 4;
            let start = local_idx * stride;
            if start + stride <= data.len() {
                Value::FixedList(data[start..start + stride].to_vec())
            } else {
                Value::Null
            }
        }
        ColumnData::Float16List { data, dim } => {
            if *dim == 0 {
                return Value::Null;
            }
            let stride = *dim as usize * 2;
            let start = local_idx * stride;
            if start + stride <= data.len() {
                Value::FixedList(data[start..start + stride].to_vec())
            } else {
                Value::Null
            }
        }
        ColumnData::QuantizedList { data, dim, codec } => {
            let Ok(stride) = codec.row_width(*dim as usize) else {
                return Value::Null;
            };
            let start = local_idx * stride;
            if stride > 0 && start + stride <= data.len() {
                Value::FixedList(data[start..start + stride].to_vec())
            } else {
                Value::Null
            }
        }
        ColumnData::StringDict {
            indices,
            dict_offsets,
            dict_data,
            ..
        } => {
            if local_idx < indices.len() {
                let di = indices[local_idx];
                if di == 0 {
                    Value::Null
                } else {
                    let idx = (di - 1) as usize;
                    if idx < dict_offsets.len() {
                        let s = dict_offsets[idx] as usize;
                        let e = if idx + 1 < dict_offsets.len() {
                            dict_offsets[idx + 1] as usize
                        } else {
                            dict_data.len()
                        };
                        Value::String(
                            std::str::from_utf8(&dict_data[s..e])
                                .unwrap_or("")
                                .to_string(),
                        )
                    } else {
                        Value::Null
                    }
                }
            } else {
                Value::Null
            }
        }
    }
}

/// Order-preserving key of a string's first eight bytes.
///
/// The key is the big-endian u64 of the zero-padded prefix with the sign bit
/// flipped, so comparing keys as `i64` gives the same order as comparing the
/// padded byte prefixes. Two strings whose keys differ are ordered by those
/// keys; equal keys mean "not decisive" (one string may be a prefix of the
/// other), which callers treat conservatively.
pub(super) fn string_prefix_key(value: &[u8]) -> i64 {
    string_byte_key(value, 0)
}

/// Order-preserving key of the eight bytes starting at `offset`.
///
/// `offset = 8` gives the "tail" key used by the second string value-range
/// entry: values sharing their first eight bytes (timestamps, UUIDs, prefixed
/// ids) are indistinguishable to `string_prefix_key`, while their tails still
/// differ. Bytes past the value are zero padding, which keeps the mapping
/// injective on the eight-byte window: two values whose first 16 bytes differ
/// always get different keys, so a range that excludes the candidate's key
/// proves the candidate absent.
pub(super) fn string_tail_key(value: &[u8]) -> i64 {
    string_byte_key(value, 8)
}

fn string_byte_key(value: &[u8], offset: usize) -> i64 {
    let mut window = [0u8; 8];
    if value.len() > offset {
        let end = value.len().min(offset + 8);
        window[..end - offset].copy_from_slice(&value[offset..end]);
    }
    (u64::from_be_bytes(window) ^ (1u64 << 63)) as i64
}

/// Column names of one typed bucket in a deterministic order.
///
/// Schema inference used to iterate the bucket `HashMap` directly. Its hasher
/// seeds per process, so the inferred column order — and with it the physical
/// layout of every Row Group — differed between runs of the identical workload.
/// Sorting makes the same input always produce the same file, which is a
/// prerequisite for reproducible builds, stable performance comparisons, and
/// any future content-addressed storage.
fn sorted_keys<V>(bucket: &HashMap<String, V>) -> Vec<&String> {
    let mut names: Vec<&String> = bucket.keys().collect();
    names.sort();
    names
}

/// Row group that can contain `id`, or `None` when no group's id range covers it.
///
/// Row groups are published in id order — appends extend the id sequence and the
/// rewrite paths preserve row order — so `min_id` is non-decreasing and the last
/// group whose `min_id <= id` is the only candidate. This is the point-read
/// directory lookup; the linear walk it replaces cost one footer comparison per
/// row group on every `_id = X` access.
/// The bit vector is what a scan actually reads, so counting it is the authority
/// for how far the active row space has been compacted — a per-group
/// `deletion_count` summary can lag a partially rewritten footer, and a
/// per-group prefix cannot express a deletion *inside* the row's own group.
fn count_deleted_bits(deletions: &[u8], end: usize) -> usize {
    let whole_bytes = end / 8;
    let mut total: usize = deletions
        .iter()
        .take(whole_bytes.min(deletions.len()))
        .map(|byte| byte.count_ones() as usize)
        .sum();
    // The trailing partial byte must not count bits past `end`.
    if whole_bytes < deletions.len() {
        let remaining = end % 8;
        if remaining > 0 {
            total += (deletions[whole_bytes] & ((1u8 << remaining) - 1)).count_ones() as usize;
        }
    }
    total
}

fn find_row_group_for_id(row_groups: &[RowGroupMeta], id: u64) -> Option<usize> {
    let end = row_groups.partition_point(|rg| rg.min_id <= id);
    if end == 0 {
        return None;
    }
    let index = end - 1;
    let rg = &row_groups[index];
    (rg.row_count > 0 && id <= rg.max_id).then_some(index)
}

#[cfg(test)]
thread_local! {
    /// Compressed point reads served from the row group's column directory on
    /// this thread (as opposed to the sequential body walk that has to decode
    /// column order to find the row). Proves the directory lane is the one that
    /// answered, not merely that both lanes agree.
    pub(crate) static COMPRESSED_DIRECTORY_POINT_READS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Compressed point reads served from the column directory on this thread.
#[cfg(test)]
pub(crate) fn compressed_directory_point_reads() -> usize {
    COMPRESSED_DIRECTORY_POINT_READS.with(|count| count.get())
}

/// One column value at `local_idx`, decoded from that column's bytes.
///
/// Both point-read lanes go through here: the directory lane, which jumps
/// straight to the columns it was asked for, and the sequential lane that walks
/// the body when a group carries no usable directory. They used to keep separate
/// copies of this match, and the copies drifted — the directory lane never got
/// the targeted BITPACK/RLE readers, so serving a compressed group from the
/// directory silently fell back to decoding whole columns. One decoder means a
/// new encoding cannot reach only one lane.
/// Decode one list row payload into `Value::Array` for the point lanes.
fn list_row_value(bytes: &[u8]) -> crate::data::Value {
    match crate::storage::on_demand::decode_list_row_payload(bytes) {
        Ok((_, values)) => crate::data::Value::Array(values),
        Err(_) => crate::data::Value::Null,
    }
}

fn decode_point_column_value(
    col_bytes: &[u8],
    col_type: ColumnType,
    encoding_version: u8,
    local_idx: usize,
    read_blob: &dyn Fn(&[u8]) -> io::Result<Vec<u8>>,
) -> io::Result<crate::data::Value> {
    use crate::data::Value;
    let enc_offset = if rg_columns_are_encoded(encoding_version) { 1 } else { 0 };
    let encoding = if rg_columns_are_encoded(encoding_version) && !col_bytes.is_empty() {
        col_bytes[0]
    } else {
        COL_ENCODING_PLAIN
    };
    let data_bytes = col_bytes.get(enc_offset..).unwrap_or(&[]);
    let val = match (encoding, col_type) {
                    (
                        COL_ENCODING_PLAIN,
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => {
                        let off = 8 + local_idx * 8;
                        if off + 8 <= data_bytes.len() {
                            Value::Int64(i64::from_le_bytes(
                                data_bytes[off..off + 8].try_into().unwrap(),
                            ))
                        } else {
                            Value::Null
                        }
                    }
                    (COL_ENCODING_PLAIN, ColumnType::Float64 | ColumnType::Float32) => {
                        let off = 8 + local_idx * 8;
                        if off + 8 <= data_bytes.len() {
                            Value::Float64(f64::from_le_bytes(
                                data_bytes[off..off + 8].try_into().unwrap(),
                            ))
                        } else {
                            Value::Null
                        }
                    }
                    (COL_ENCODING_PLAIN_F32, ColumnType::Float32) => {
                        let off = 8 + local_idx * 4;
                        if off + 4 <= data_bytes.len() {
                            Value::Float64(
                                f32::from_le_bytes(data_bytes[off..off + 4].try_into().unwrap())
                                    as f64,
                            )
                        } else {
                            Value::Null
                        }
                    }
                    (COL_ENCODING_FLOAT_DICTIONARY, ColumnType::Float64 | ColumnType::Float32) => {
                        FloatDictView::parse(data_bytes)?
                            .value(local_idx)
                            .map(Value::Float64)
                            .unwrap_or(Value::Null)
                    }
                    (COL_ENCODING_PLAIN, ColumnType::Bool) => {
                        let byte_off = 8 + local_idx / 8;
                        if byte_off < data_bytes.len() {
                            Value::Bool((data_bytes[byte_off] >> (local_idx % 8)) & 1 == 1)
                        } else {
                            Value::Null
                        }
                    }
                    (COL_ENCODING_PLAIN, ColumnType::String) => {
                        if data_bytes.len() >= 8 {
                            let count =
                                u64::from_le_bytes(data_bytes[0..8].try_into().unwrap()) as usize;
                            let off_s = 8 + local_idx * 4;
                            let off_e = 8 + (local_idx + 1) * 4;
                            if off_e + 4 <= data_bytes.len() && local_idx < count {
                                let s = u32::from_le_bytes(
                                    data_bytes[off_s..off_s + 4].try_into().unwrap(),
                                ) as usize;
                                let e = u32::from_le_bytes(
                                    data_bytes[off_e..off_e + 4].try_into().unwrap(),
                                ) as usize;
                                let ds = 8 + (count + 1) * 4 + 8;
                                if ds + e <= data_bytes.len() {
                                    Value::String(
                                        std::str::from_utf8(&data_bytes[ds + s..ds + e])
                                            .unwrap_or("")
                                            .to_string(),
                                    )
                                } else {
                                    Value::Null
                                }
                            } else {
                                Value::Null
                            }
                        } else {
                            Value::Null
                        }
                    }
                    // Vector columns: [count:u64][dim:u32][raw rows]. A point read
                    // needs one row, not the whole 200k x dim buffer.
                    (
                        COL_ENCODING_PLAIN,
                        ColumnType::FixedList | ColumnType::Float16List,
                    ) => {
                        if data_bytes.len() >= 12 {
                            let count =
                                u64::from_le_bytes(data_bytes[0..8].try_into().unwrap()) as usize;
                            let dim =
                                u32::from_le_bytes(data_bytes[8..12].try_into().unwrap()) as usize;
                            let width = match col_type {
                                ColumnType::Float16List | ColumnType::BFloat16List => dim * 2,
                                _ => dim * 4,
                            };
                            let off = 12 + local_idx * width;
                            if local_idx < count && width > 0 && off + width <= data_bytes.len() {
                                Value::FixedList(data_bytes[off..off + width].to_vec())
                            } else {
                                Value::Null
                            }
                        } else {
                            Value::Null
                        }
                    }
                    // Dictionary strings decode one entry, not the whole column.
                    (COL_ENCODING_COMPACT_DICTIONARY, ColumnType::StringDict) => {
                        let view = StringDictView::parse(data_bytes, true)?;
                        view.index(local_idx)
                            .and_then(|index| view.value(index))
                            .map(|bytes| {
                                Value::String(String::from_utf8_lossy(bytes).into_owned())
                            })
                            .unwrap_or(Value::Null)
                    }
                    (COL_ENCODING_PLAIN, ColumnType::StringDict) => {
                        let view = StringDictView::parse(data_bytes, false)?;
                        view.index(local_idx)
                            .and_then(|index| view.value(index))
                            .map(|bytes| {
                                Value::String(String::from_utf8_lossy(bytes).into_owned())
                            })
                            .unwrap_or(Value::Null)
                    }
                    (COL_ENCODING_PLAIN, ColumnType::Binary | ColumnType::Blob | ColumnType::Uuid | ColumnType::Decimal128 | ColumnType::List) => {
                        // [count:u64][(start:u32,end:u32) × count][data_len:u64][data]
                        if data_bytes.len() >= 8 {
                            let count =
                                u64::from_le_bytes(data_bytes[0..8].try_into().unwrap()) as usize;
                            let off_s = 8 + local_idx * 4;
                            let off_e = 8 + (local_idx + 1) * 4;
                            if off_e + 4 <= data_bytes.len() && local_idx < count {
                                let start = u32::from_le_bytes(
                                    data_bytes[off_s..off_s + 4].try_into().unwrap(),
                                ) as usize;
                                let end = u32::from_le_bytes(
                                    data_bytes[off_e..off_e + 4].try_into().unwrap(),
                                ) as usize;
                                let data_start = 8 + (count + 1) * 4 + 8;
                                if data_start + end <= data_bytes.len() && start <= end {
                                    let bytes = data_bytes[data_start + start..data_start + end].to_vec();
                                    if col_type == ColumnType::Blob {
                                        // A Blob cell holds a sidecar descriptor
                                        // (inline / packed / dedicated); the
                                        // resolver returns the payload bytes and
                                        // passes a plain value through unchanged.
                                        Value::Blob(read_blob(&bytes)?)
                                    } else if col_type == ColumnType::List {
                                        list_row_value(&bytes)
                                    } else {
                                        Value::Binary(bytes)
                                    }
                                } else {
                                    Value::Null
                                }
                            } else {
                                Value::Null
                            }
                        } else {
                            Value::Null
                        }
                    }
                    // Targeted decodes: the compressed fallback has the whole
                    // row-group body in memory, so decoding a single value beats
                    // decoding the column (the default arm below still does that
                    // for the encodings without a per-value reader).
                    (
                        COL_ENCODING_BITPACK,
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => bitpack_decode_at_idx(data_bytes, local_idx)
                        .map(Value::Int64)
                        .unwrap_or(Value::Null),
                    (
                        COL_ENCODING_RLE,
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => {
                        // [count:u64][num_runs:u64][(value:i64, run_len:u32) × runs]
                        let mut value = Value::Null;
                        if data_bytes.len() >= 16 {
                            let count =
                                u64::from_le_bytes(data_bytes[0..8].try_into().unwrap()) as usize;
                            let num_runs =
                                u64::from_le_bytes(data_bytes[8..16].try_into().unwrap()) as usize;
                            if local_idx < count {
                                let mut cumulative = 0usize;
                                for run in 0..num_runs {
                                    let off = 16 + run * 12;
                                    if off + 12 > data_bytes.len() {
                                        break;
                                    }
                                    let run_len = u32::from_le_bytes(
                                        data_bytes[off + 8..off + 12].try_into().unwrap(),
                                    ) as usize;
                                    cumulative += run_len;
                                    if local_idx < cumulative {
                                        value = Value::Int64(i64::from_le_bytes(
                                            data_bytes[off..off + 8].try_into().unwrap(),
                                        ));
                                        break;
                                    }
                                }
                            }
                        }
                        value
                    }
                    (COL_ENCODING_RLE_BOOL, ColumnType::Bool) => {
                        let mut value = Value::Null;
                        if data_bytes.len() >= 16 {
                            let count =
                                u64::from_le_bytes(data_bytes[0..8].try_into().unwrap()) as usize;
                            let num_runs =
                                u64::from_le_bytes(data_bytes[8..16].try_into().unwrap()) as usize;
                            if local_idx < count {
                                let mut cumulative = 0usize;
                                for run in 0..num_runs {
                                    let off = 16 + run * 5;
                                    if off + 5 > data_bytes.len() {
                                        break;
                                    }
                                    let run_len = u32::from_le_bytes(
                                        data_bytes[off + 1..off + 5].try_into().unwrap(),
                                    ) as usize;
                                    cumulative += run_len;
                                    if local_idx < cumulative {
                                        value = Value::Bool(data_bytes[off] != 0);
                                        break;
                                    }
                                }
                            }
                        }
                        value
                    }
                    _ => {
                        let (cd, _) = if rg_columns_are_encoded(encoding_version) {
                            read_column_encoded(col_bytes, col_type)?
                        } else {
                            ColumnData::from_bytes_typed(col_bytes, col_type)?
                        };
                        column_value_at(&cd, local_idx)
                    }
                };
    Ok(val)
}

impl OnDemandStorage {
    /// Physical row position of every requested id, from the row-group directory.
    ///
    /// The mapping is only exact while each row group holds a dense, undeleted id
    /// range: then `id - min_id` is the local index and the cumulative row counts
    /// give the global one. `None` means the directory cannot prove that (a gap,
    /// a count/range mismatch or a deletion vector), and the caller has to map
    /// the ids through the `_id` column instead.
    ///
    /// This exists because reading the whole `_id` column to locate a minority of
    /// rows costs more than the row read itself on a wide table.
    pub fn positions_for_ids(&self, ids: &[u64]) -> io::Result<Option<Vec<usize>>> {
        let Some(footer) = self.get_or_load_footer()? else {
            return Ok(None);
        };
        let mut starts: Vec<usize> = Vec::with_capacity(footer.row_groups.len());
        let mut cumulative = 0usize;
        for rg in &footer.row_groups {
            if rg.row_count > 0
                && (rg.deletion_count > 0
                    || rg.max_id < rg.min_id
                    || rg.max_id - rg.min_id + 1 != u64::from(rg.row_count))
            {
                return Ok(None);
            }
            starts.push(cumulative);
            cumulative += rg.row_count as usize;
        }

        let mut positions = Vec::with_capacity(ids.len());
        for &id in ids {
            // An id no group covers was deleted or never existed; the id reader
            // skips it the same way.
            let Some(rg_i) = find_row_group_for_id(&footer.row_groups, id) else {
                continue;
            };
            positions.push(starts[rg_i] + (id - footer.row_groups[rg_i].min_id) as usize);
        }
        Ok(Some(positions))
    }

    /// `positions_for_ids` declines as soon as a group carries deletions, because
    /// its dense-id arithmetic would otherwise return a position for a deleted
    /// row. A deletion does not disturb that arithmetic — the deleted row's bytes
    /// are still on disk — so the positions stay exact and the *caller* decides
    /// what to do with the hidden ones. Groups whose ids are not dense still
    /// decline: only the deletion case has an exact directory answer.
    pub fn positions_for_ids_including_deleted(
        &self,
        ids: &[u64],
    ) -> io::Result<Option<Vec<usize>>> {
        let Some(footer) = self.get_or_load_footer()? else {
            return Ok(None);
        };
        let mut starts: Vec<usize> = Vec::with_capacity(footer.row_groups.len());
        let mut cumulative = 0usize;
        for rg in &footer.row_groups {
            if rg.row_count > 0
                && (rg.max_id < rg.min_id || rg.max_id - rg.min_id + 1 != u64::from(rg.row_count))
            {
                return Ok(None);
            }
            starts.push(cumulative);
            cumulative += rg.row_count as usize;
        }
        let mut positions = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(rg_i) = find_row_group_for_id(&footer.row_groups, id) else {
                continue;
            };
            positions.push(starts[rg_i] + (id - footer.row_groups[rg_i].min_id) as usize);
        }
        Ok(Some(positions))
    }
    /// Returns `None` when the directory cannot place the ids (non-dense groups),
    /// exactly like `positions_for_ids`, and when the group holds no deletions it
    /// defers to `positions_for_ids` so the clean path keeps its exact behaviour.
    pub fn active_positions_for_ids(&self, ids: &[u64]) -> io::Result<Option<Vec<usize>>> {
        let Some(footer) = self.get_or_load_footer()? else {
            return Ok(None);
        };
        if !footer.row_groups.iter().any(|rg| rg.deletion_count > 0) {
            return self.positions_for_ids(ids);
        }
        // The persisted vector is only the whole answer while no *unpersisted*
        // deletion shadows it. `self.deleted` is indexed over the write buffer
        // (base mirror plus appended tail), so its bits cannot be compared with
        // the on-disk byte positions, and a buffer that mirrors the base (or an
        // appended tail) makes the on-disk index name the wrong row. The id
        // reader the caller falls back to merges both overlays correctly.
        if self.pending_v4_in_memory_rows() > 0
            || self.buffered_row_count() as u64 > self.persisted_row_count.load(Ordering::SeqCst)
            || self.deleted.read().iter().any(|byte| *byte != 0)
        {
            return Ok(None);
        }
        let mut starts: Vec<usize> = Vec::with_capacity(footer.row_groups.len());
        let mut cumulative = 0usize;
        for rg in &footer.row_groups {
            if rg.row_count > 0
                && (rg.max_id < rg.min_id || rg.max_id - rg.min_id + 1 != u64::from(rg.row_count))
            {
                return Ok(None);
            }
            starts.push(cumulative);
            cumulative += rg.row_count as usize;
        }
        let deletions = self.persisted_deletion_bitmap()?;
        let mut positions = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(rg_i) = find_row_group_for_id(&footer.row_groups, id) else {
                continue;
            };
            let physical = starts[rg_i] + (id - footer.row_groups[rg_i].min_id) as usize;
            // The *bit* is authoritative, not the footer's `deletion_count`: the
            // counter is a summary that a partially rewritten footer can lag, and
            // treating a stale zero as "row alive" would hand the caller a
            // position for a row the scan refuses to return.
            if !deletions.is_empty() {
                let byte = physical / 8;
                if byte >= deletions.len() || (deletions[byte] >> (physical % 8)) & 1 == 1 {
                    continue;
                }
            }
            // The active row number is the physical one minus every deletion at
            // or before it — including the ones *inside* this group, which a
            // per-group prefix cannot express. Counting the bits directly also
            // keeps this in step with what the scan reads.
            positions.push(physical - count_deleted_bits(&deletions, physical));
        }
        Ok(Some(positions))
    }
    /// Returns the untouched positions when no deletion is set, so a clean table
    /// pays one footer walk.
    pub fn activate_positions(&self, positions: &mut Vec<usize>) -> io::Result<()> {
        let Some(footer) = self.get_or_load_footer()? else {
            return Ok(());
        };
        if !footer.row_groups.iter().any(|rg| rg.deletion_count > 0) {
            return Ok(());
        }
        let deletions = self.persisted_deletion_bitmap()?;
        if deletions.is_empty() {
            return Ok(());
        }
        positions.retain_mut(|position| {
            let byte = *position / 8;
            if byte >= deletions.len() || (deletions[byte] >> (*position % 8)) & 1 == 1 {
                return false;
            }
            *position -= count_deleted_bits(&deletions, *position);
            true
        });
        Ok(())
    }
    /// Append one borrowed row to an existing schema without allocating ColumnValue objects.
    pub fn insert_one_schema_stable_borrowed(
        &self,
        values: &[SchemaStableValue<'_>],
    ) -> io::Result<u64> {
        let schema = self.schema.read();
        let schema_len = schema.column_count();
        if schema_len == 0 || values.len() != schema_len {
            return Err(err_input(
                "schema-stable insert requires exact schema values",
            ));
        }

        for (idx, value) in values.iter().enumerate() {
            let dtype = schema.columns[idx].1;
            let valid = matches!(
                (dtype, value),
                (ColumnType::Bool, SchemaStableValue::Bool(_))
                    | (ColumnType::Int8, SchemaStableValue::Int64(_))
                    | (ColumnType::Int16, SchemaStableValue::Int64(_))
                    | (ColumnType::Int32, SchemaStableValue::Int64(_))
                    | (ColumnType::Int64, SchemaStableValue::Int64(_))
                    | (ColumnType::UInt8, SchemaStableValue::Int64(_))
                    | (ColumnType::UInt16, SchemaStableValue::Int64(_))
                    | (ColumnType::UInt32, SchemaStableValue::Int64(_))
                    | (ColumnType::UInt64, SchemaStableValue::Int64(_))
                    | (ColumnType::Timestamp, SchemaStableValue::Int64(_))
                    | (ColumnType::Date, SchemaStableValue::Int64(_))
                    | (ColumnType::Float32, SchemaStableValue::Float64(_))
                    | (ColumnType::Float64, SchemaStableValue::Float64(_))
                    | (ColumnType::String, SchemaStableValue::Str(_))
                    | (ColumnType::Binary, SchemaStableValue::Binary(_))
                    | (ColumnType::Extension, SchemaStableValue::Binary(_))
            );
            if !valid {
                return Err(err_input("schema-stable insert value type mismatch"));
            }
        }
        if self.columns.read().len() < schema_len {
            return Err(err_data("column storage shorter than schema"));
        }

        self.ensure_id_block(1)?;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let row_idx = {
            let mut ids = self.ids.write();
            let row_idx = ids.len();
            ids.push(id);
            row_idx
        };

        {
            let mut columns = self.columns.write();
            for (idx, value) in values.iter().enumerate() {
                match (schema.columns[idx].1, value) {
                    (ColumnType::Bool, SchemaStableValue::Bool(v)) => columns[idx].push_bool(*v),
                    (
                        ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::Int64
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                        SchemaStableValue::Int64(v),
                    ) => columns[idx].push_i64(*v),
                    (ColumnType::Float32 | ColumnType::Float64, SchemaStableValue::Float64(v)) => {
                        columns[idx].push_f64(*v)
                    }
                    (ColumnType::String, SchemaStableValue::Str(v)) => columns[idx].push_string(v),
                    (ColumnType::Binary | ColumnType::Extension, SchemaStableValue::Binary(v)) => {
                        columns[idx].push_bytes(v)
                    }
                    _ => unreachable!("validated schema-stable insert value"),
                }
            }
        }

        {
            let mut header = self.header.write();
            header.row_count += 1;
            header.column_count = schema_len as u32;
            header.modified_at = chrono::Utc::now().timestamp();
        }

        {
            let mut id_to_idx = self.id_to_idx.write();
            if let Some(map) = id_to_idx.as_mut() {
                map.insert(id, row_idx);
            }
        }

        {
            let mut deleted = self.deleted.write();
            deleted.resize((row_idx + 8) / 8, 0);
        }

        self.active_count.fetch_add(1, Ordering::Relaxed);
        self.record_pending_rows(1)?;
        self.maybe_auto_flush()?;
        crate::storage::epoch::bump(&self.path);
        Ok(id)
    }

    /// Read IDs for specific global row indices from mmap.
    /// Returns Vec<u64> of IDs corresponding to the given indices.
    pub fn get_ids_for_global_indices_mmap(&self, indices: &[usize]) -> io::Result<Vec<u64>> {
        let footer = match self.get_or_load_footer()? {
            Some(f) => f,
            None => return Ok(vec![]),
        };
        // Build RG bounds
        let mut rg_bounds: Vec<(usize, usize)> = Vec::new();
        let mut cumulative = 0usize;
        for rg in &footer.row_groups {
            let n = rg.row_count as usize;
            rg_bounds.push((cumulative, cumulative + n));
            cumulative += n;
        }

        let file_guard = self.file.read();
        let file = file_guard
            .as_ref()
            .ok_or_else(|| err_not_conn("File not open for ID read"))?;
        let mut mmap_guard = self.mmap_cache.write();
        let mmap_ref = mmap_guard.get_or_create(file)?;

        let mut result = Vec::with_capacity(indices.len());
        for &idx in indices {
            let mut found = false;
            for (rg_i, &(start, end)) in rg_bounds.iter().enumerate() {
                if idx >= start && idx < end {
                    let local = idx - start;
                    let rg_meta = &footer.row_groups[rg_i];
                    let rg_end = (rg_meta.offset + rg_meta.data_size) as usize;
                    if rg_end <= mmap_ref.len() {
                        let rg_bytes = &mmap_ref[rg_meta.offset as usize..rg_end];
                        let compress_flag = if rg_bytes.len() >= 32 {
                            rg_bytes[28]
                        } else {
                            RG_COMPRESS_NONE
                        };
                        let decompressed = self.decompressed_rg_body(
                            rg_meta.offset,
                            rg_meta.offset + rg_meta.data_size,
                            compress_flag,
                            rg_bytes.get(32..).unwrap_or(&[]),
                        )?;
                        let body: &[u8] = decompressed
                            .as_ref()
                            .map(|buf| buf.as_slice())
                            .unwrap_or(rg_bytes.get(32..).unwrap_or(&[]));
                        let id_encoding = rg_bytes.get(30).copied().unwrap_or(RG_IDS_PLAIN);
                        if let Some(id) =
                            rg_id_at(body, end - start, rg_meta.min_id, id_encoding, local)
                        {
                            result.push(id);
                            found = true;
                        }
                    }
                    break;
                }
            }
            if !found {
                result.push(0);
            }
        }
        Ok(result)
    }
    // ========================================================================
    // Write APIs
    // ========================================================================

    /// Insert typed columns directly
    pub fn insert_typed(
        &self,
        int_columns: HashMap<String, Vec<i64>>,
        float_columns: HashMap<String, Vec<f64>>,
        string_columns: HashMap<String, Vec<String>>,
        binary_columns: HashMap<String, Vec<Vec<u8>>>,
        bool_columns: HashMap<String, Vec<bool>>,
    ) -> io::Result<Vec<u64>> {
        // Determine row count as maximum across all columns (for heterogeneous schemas)
        let row_count = int_columns
            .values()
            .map(|v| v.len())
            .max()
            .unwrap_or(0)
            .max(float_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(string_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(binary_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(bool_columns.values().map(|v| v.len()).max().unwrap_or(0));

        if row_count == 0 {
            return Ok(Vec::new());
        }

        // Allocate from the block this process reserved (see `ensure_id_block`).
        self.ensure_id_block(row_count)?;
        let start_id = self.next_id.fetch_add(row_count as u64, Ordering::SeqCst);
        let ids: Vec<u64> = (start_id..start_id + row_count as u64).collect();

        // Ensure schema has all columns, padding existing rows with defaults for new columns
        {
            let mut schema = self.schema.write();
            let mut columns = self.columns.write();
            let mut nulls = self.nulls.write();
            let existing_row_count = self.ids.read().len();

            // First, add any new columns to schema
            for name in sorted_keys(&int_columns) {
                schema.add_column(name, ColumnType::Int64);
            }
            for name in sorted_keys(&float_columns) {
                schema.add_column(name, ColumnType::Float64);
            }
            for name in sorted_keys(&string_columns) {
                schema.add_column(name, ColumnType::String);
            }
            for name in sorted_keys(&binary_columns) {
                schema.add_column(name, ColumnType::Binary);
            }
            for name in sorted_keys(&bool_columns) {
                schema.add_column(name, ColumnType::Bool);
            }

            // Then, ensure columns vector matches schema (using correct types from schema)
            while columns.len() < schema.column_count() {
                let col_idx = columns.len();
                let (_, col_type) = &schema.columns[col_idx];
                let mut col = ColumnData::new(*col_type);
                // Pad with defaults for existing rows
                if existing_row_count > 0 {
                    match &mut col {
                        ColumnData::Int64(v) => v.resize(existing_row_count, 0),
                        ColumnData::Float64(v) => v.resize(existing_row_count, 0.0),
                        ColumnData::String { offsets, .. } => {
                            for _ in 0..existing_row_count {
                                offsets.push(0);
                            }
                        }
                        ColumnData::Binary { offsets, .. } => {
                            for _ in 0..existing_row_count {
                                offsets.push(0);
                            }
                        }
                        ColumnData::Bool { len, .. } => {
                            *len = existing_row_count;
                        }
                        _ => {}
                    }
                }
                columns.push(col);
                // The padded rows have no value for this column: mark them NULL.
                nulls.push(missing_rows_null_bitmap(existing_row_count));
            }
        }

        // OPTIMIZATION: combine ID append + column append + metadata updates
        // to minimize lock acquire/release overhead
        let col_count_for_header;
        {
            let schema = self.schema.read();
            col_count_for_header = schema.column_count() as u32;
            let mut ids_guard = self.ids.write();
            let start_idx = ids_guard.len();
            ids_guard.extend_from_slice(&ids);
            let total_rows_after = ids_guard.len();
            drop(ids_guard);

            // Append column data (schema read lock still held)
            let mut columns = self.columns.write();
            for (name, values) in int_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_i64(&values);
                }
            }
            for (name, values) in float_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_f64(&values);
                }
            }
            for (name, values) in string_columns {
                if let Some(idx) = schema.get_index(&name) {
                    if idx < columns.len() {
                        match &columns[idx] {
                            ColumnData::String { .. } => {
                                columns[idx].extend_strings(&values);
                            }
                            ColumnData::StringDict {
                                indices,
                                dict_offsets,
                                dict_data,
                            } => {
                                let mut new_offsets = vec![0u64];
                                let mut new_data = Vec::new();
                                for &dict_idx in indices {
                                    if dict_idx == 0 {
                                        new_offsets.push(new_data.len() as u64);
                                    } else {
                                        let actual_idx = (dict_idx - 1) as usize;
                                        if actual_idx + 1 < dict_offsets.len() {
                                            let start = dict_offsets[actual_idx] as usize;
                                            let end = dict_offsets[actual_idx + 1] as usize;
                                            new_data.extend_from_slice(&dict_data[start..end]);
                                        }
                                        new_offsets.push(new_data.len() as u64);
                                    }
                                }
                                columns[idx] = ColumnData::String {
                                    offsets: new_offsets,
                                    data: new_data,
                                };
                                columns[idx].extend_strings(&values);
                            }
                            _ => {
                                columns[idx] = ColumnData::new(ColumnType::String);
                                columns[idx].extend_strings(&values);
                            }
                        }
                    }
                }
            }
            for (name, values) in binary_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_bytes(&values);
                }
            }
            for (name, values) in bool_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_bools(&values);
                }
            }
            drop(columns);
            drop(schema);

            // Update id_to_idx if already built (avoid rebuilding)
            {
                let mut id_to_idx = self.id_to_idx.write();
                if let Some(map) = id_to_idx.as_mut() {
                    for (i, &id) in ids.iter().enumerate() {
                        map.insert(id, start_idx + i);
                    }
                }
            }

            // Extend deleted bitmap
            {
                let mut deleted = self.deleted.write();
                let new_len = (total_rows_after + 7) / 8;
                deleted.resize(new_len, 0);
            }
        }

        // Update header
        {
            let mut header = self.header.write();
            header.row_count += row_count as u64;
            header.column_count = col_count_for_header;
            header.modified_at = chrono::Utc::now().timestamp();
        }

        // Update active count (new rows are not deleted)
        self.active_count
            .fetch_add(row_count as u64, Ordering::Relaxed);
        self.record_pending_rows(row_count)?;

        Ok(ids)
    }

    /// Insert typed columns with EXPLICIT IDs (used during delta compaction)
    /// This preserves the original IDs from delta file instead of generating new ones
    fn insert_typed_with_ids(
        &self,
        ids: &[u64],
        int_columns: HashMap<String, Vec<i64>>,
        float_columns: HashMap<String, Vec<f64>>,
        string_columns: HashMap<String, Vec<String>>,
        binary_columns: HashMap<String, Vec<Vec<u8>>>,
        bool_columns: HashMap<String, Vec<bool>>,
    ) -> io::Result<()> {
        let row_count = ids.len();
        if row_count == 0 {
            return Ok(());
        }

        // Update next_id to be greater than any provided ID
        for &id in ids {
            let current = self.next_id.load(Ordering::SeqCst);
            if id >= current {
                self.next_id.store(id + 1, Ordering::SeqCst);
            }
        }

        // Ensure schema has all columns
        {
            let mut schema = self.schema.write();
            let mut columns = self.columns.write();
            let mut nulls = self.nulls.write();
            let existing_row_count = self.ids.read().len();

            for name in sorted_keys(&int_columns) {
                schema.add_column(name, ColumnType::Int64);
            }
            for name in sorted_keys(&float_columns) {
                schema.add_column(name, ColumnType::Float64);
            }
            for name in sorted_keys(&string_columns) {
                schema.add_column(name, ColumnType::String);
            }
            for name in sorted_keys(&binary_columns) {
                schema.add_column(name, ColumnType::Binary);
            }
            for name in sorted_keys(&bool_columns) {
                schema.add_column(name, ColumnType::Bool);
            }

            while columns.len() < schema.column_count() {
                let col_idx = columns.len();
                let (_, col_type) = &schema.columns[col_idx];
                let mut col = ColumnData::new(*col_type);
                if existing_row_count > 0 {
                    match &mut col {
                        ColumnData::Int64(v) => v.resize(existing_row_count, 0),
                        ColumnData::Float64(v) => v.resize(existing_row_count, 0.0),
                        ColumnData::String { offsets, .. } => {
                            for _ in 0..existing_row_count {
                                offsets.push(0);
                            }
                        }
                        ColumnData::Binary { offsets, .. } => {
                            for _ in 0..existing_row_count {
                                offsets.push(0);
                            }
                        }
                        ColumnData::Bool { len, .. } => {
                            *len = existing_row_count;
                        }
                        ColumnData::StringDict { indices, .. } => {
                            indices.resize(existing_row_count, 0);
                        }
                        ColumnData::FixedList { .. } => {} // pads implicitly
                        ColumnData::Float16List { .. } => {} // pads implicitly
                        ColumnData::QuantizedList { .. } => {} // pads implicitly until dimension is known
                    }
                }
                columns.push(col);
                // The padded rows have no value for this column: mark them NULL.
                nulls.push(missing_rows_null_bitmap(existing_row_count));
            }
        }

        // Append IDs
        {
            let mut ids_vec = self.ids.write();
            ids_vec.extend_from_slice(ids);
        }

        // Append column data
        {
            let schema = self.schema.read();
            let mut columns = self.columns.write();

            for (name, values) in int_columns {
                if let Some(idx) = schema.get_index(&name) {
                    if idx < columns.len() {
                        columns[idx].extend_i64(&values);
                    }
                }
            }

            for (name, values) in float_columns {
                if let Some(idx) = schema.get_index(&name) {
                    if idx < columns.len() {
                        columns[idx].extend_f64(&values);
                    }
                }
            }

            for (name, values) in string_columns {
                if let Some(idx) = schema.get_index(&name) {
                    if idx < columns.len() {
                        match &columns[idx] {
                            ColumnData::String { .. } => {
                                columns[idx].extend_strings(&values);
                            }
                            ColumnData::StringDict {
                                indices,
                                dict_offsets,
                                dict_data,
                            } => {
                                let mut new_offsets = vec![0u64];
                                let mut new_data = Vec::new();
                                for &dict_idx in indices {
                                    if dict_idx == 0 {
                                        new_offsets.push(new_data.len() as u64);
                                    } else {
                                        let actual_idx = (dict_idx - 1) as usize;
                                        if actual_idx + 1 < dict_offsets.len() {
                                            let start = dict_offsets[actual_idx] as usize;
                                            let end = dict_offsets[actual_idx + 1] as usize;
                                            new_data.extend_from_slice(&dict_data[start..end]);
                                        }
                                        new_offsets.push(new_data.len() as u64);
                                    }
                                }
                                columns[idx] = ColumnData::String {
                                    offsets: new_offsets,
                                    data: new_data,
                                };
                                columns[idx].extend_strings(&values);
                            }
                            _ => {
                                columns[idx] = ColumnData::new(ColumnType::String);
                                columns[idx].extend_strings(&values);
                            }
                        }
                    }
                }
            }

            for (name, values) in bool_columns {
                if let Some(idx) = schema.get_index(&name) {
                    if idx < columns.len() {
                        columns[idx].extend_bools(&values);
                    }
                }
            }

            // Pad columns that don't have new data
            for col_idx in 0..columns.len() {
                let expected_len = self.ids.read().len();
                let current_len = columns[col_idx].len();
                if current_len < expected_len {
                    let pad_count = expected_len - current_len;
                    match &mut columns[col_idx] {
                        ColumnData::Int64(v) => v.extend(std::iter::repeat(0).take(pad_count)),
                        ColumnData::Float64(v) => v.extend(std::iter::repeat(0.0).take(pad_count)),
                        ColumnData::String { offsets, .. } => {
                            for _ in 0..pad_count {
                                offsets.push(*offsets.last().unwrap_or(&0));
                            }
                        }
                        ColumnData::Binary { offsets, .. } => {
                            for _ in 0..pad_count {
                                offsets.push(*offsets.last().unwrap_or(&0));
                            }
                        }
                        ColumnData::FixedList { .. } => {} // pads implicitly
                        ColumnData::Float16List { .. } => {} // pads implicitly
                        ColumnData::QuantizedList { .. } => {} // pads implicitly until dimension is known
                        ColumnData::Bool { data, len } => {
                            for _ in 0..pad_count {
                                let byte_idx = *len / 8;
                                if byte_idx >= data.len() {
                                    data.push(0);
                                }
                                *len += 1;
                            }
                        }
                        ColumnData::StringDict { indices, .. } => {
                            indices.extend(std::iter::repeat(0).take(pad_count));
                        }
                    }
                }
            }
        }

        // Update header
        {
            let mut header = self.header.write();
            header.row_count = self.ids.read().len() as u64;
            header.column_count = self.schema.read().column_count() as u32;
        }

        // Extend deleted bitmap
        {
            let mut deleted = self.deleted.write();
            let new_len = (self.ids.read().len() + 7) / 8;
            deleted.resize(new_len, 0);
        }

        self.active_count
            .fetch_add(row_count as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Insert typed columns with explicit NULL tracking for heterogeneous schemas
    pub fn insert_typed_with_nulls(
        &self,
        int_columns: HashMap<String, Vec<i64>>,
        float_columns: HashMap<String, Vec<f64>>,
        string_columns: HashMap<String, Vec<String>>,
        binary_columns: HashMap<String, Vec<Vec<u8>>>,
        bool_columns: HashMap<String, Vec<bool>>,
        null_positions: HashMap<String, Vec<bool>>,
    ) -> io::Result<Vec<u64>> {
        self.insert_typed_with_nulls_full(
            int_columns,
            float_columns,
            string_columns,
            binary_columns,
            HashMap::new(),
            bool_columns,
            null_positions,
        )
    }

    /// Full version with fixedlist_columns support
    pub fn insert_typed_with_nulls_full(
        &self,
        int_columns: HashMap<String, Vec<i64>>,
        float_columns: HashMap<String, Vec<f64>>,
        string_columns: HashMap<String, Vec<String>>,
        binary_columns: HashMap<String, Vec<Vec<u8>>>,
        fixedlist_columns: HashMap<String, Vec<Vec<u8>>>,
        bool_columns: HashMap<String, Vec<bool>>,
        null_positions: HashMap<String, Vec<bool>>,
    ) -> io::Result<Vec<u64>> {
        self.insert_typed_with_nulls_full_with_blobs(
            int_columns,
            float_columns,
            string_columns,
            binary_columns,
            fixedlist_columns,
            HashMap::new(),
            bool_columns,
            null_positions,
        )
    }

    pub fn insert_typed_with_nulls_full_with_blobs(
        &self,
        int_columns: HashMap<String, Vec<i64>>,
        float_columns: HashMap<String, Vec<f64>>,
        string_columns: HashMap<String, Vec<String>>,
        binary_columns: HashMap<String, Vec<Vec<u8>>>,
        fixedlist_columns: HashMap<String, Vec<Vec<u8>>>,
        blob_columns: HashMap<String, Vec<Vec<u8>>>,
        bool_columns: HashMap<String, Vec<bool>>,
        null_positions: HashMap<String, Vec<bool>>,
    ) -> io::Result<Vec<u64>> {
        // Validate vector row widths before mutating IDs or column buffers.  A
        // mixed-width append would otherwise corrupt the fixed-stride layout and
        // make subsequent SIMD reads cross row boundaries.
        {
            let schema = self.schema.read();
            let columns = self.columns.read();
            // Fixed-width 16-byte columns (UUID, Decimal128) reject any other
            // width here: both the row-wise and the column-oriented store paths
            // funnel through this function, and a short value would otherwise be
            // written as-is.
            for (name, values) in &binary_columns {
                let Some(index) = schema.get_index(name) else { continue };
                if !matches!(
                    schema.columns[index].1,
                    ColumnType::Uuid | ColumnType::Decimal128
                ) {
                    continue;
                }
                let nulls = null_positions.get(name);
                for (row, bytes) in values.iter().enumerate() {
                    let is_null = nulls
                        .and_then(|mask| mask.get(row))
                        .copied()
                        .unwrap_or(false);
                    if !is_null && !bytes.is_empty() && bytes.len() != 16 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "column '{}' is a fixed-width 16-byte type; got {} bytes at row {}",
                                name,
                                bytes.len(),
                                row
                            ),
                        ));
                    }
                }
            }

            for (name, values) in &fixedlist_columns {
                let existing_dim = schema
                    .get_index(name)
                    .and_then(|idx| columns.get(idx))
                    .and_then(|column| match column {
                        ColumnData::FixedList { dim, .. }
                        | ColumnData::Float16List { dim, .. }
                        | ColumnData::QuantizedList { dim, .. } if *dim > 0 => {
                            Some(*dim as usize)
                        }
                        _ => None,
                    });
                let nulls = null_positions.get(name);
                let mut expected_dim = existing_dim;
                for (row, value) in values.iter().enumerate() {
                    if nulls.and_then(|mask| mask.get(row)).copied().unwrap_or(false) {
                        continue;
                    }
                    if value.is_empty() || value.len() % std::mem::size_of::<f32>() != 0 {
                        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                            "Vector column '{}' requires non-empty float32 vectors",
                            name
                        )));
                    }
                    let dim = value.len() / std::mem::size_of::<f32>();
                    match expected_dim {
                        Some(expected) if expected != dim => {
                            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                                "Vector column '{}' dimension mismatch: expected {}, got {} at row {}",
                                name, expected, dim, row
                            )));
                        }
                        None => expected_dim = Some(dim),
                        _ => {}
                    }
                }
            }
        }

        // Determine row count as maximum across all columns
        let row_count = int_columns
            .values()
            .map(|v| v.len())
            .max()
            .unwrap_or(0)
            .max(float_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(string_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(binary_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(
                fixedlist_columns
                    .values()
                    .map(|v| v.len())
                    .max()
                    .unwrap_or(0),
            )
            .max(blob_columns.values().map(|v| v.len()).max().unwrap_or(0))
            .max(bool_columns.values().map(|v| v.len()).max().unwrap_or(0));

        if row_count == 0 {
            return Ok(Vec::new());
        }

        // Allocate from the block this process reserved (see `ensure_id_block`).
        self.ensure_id_block(row_count)?;
        let start_id = self.next_id.fetch_add(row_count as u64, Ordering::SeqCst);
        let ids: Vec<u64> = (start_id..start_id + row_count as u64).collect();

        // Ensure schema has all columns and track column indices
        // For new columns, pad existing rows with defaults (NULL-like values)
        let mut col_name_to_idx: HashMap<String, usize> = HashMap::new();
        {
            let mut schema = self.schema.write();
            let mut columns = self.columns.write();
            let mut nulls = self.nulls.write();
            let existing_row_count = self.ids.read().len();

            for name in sorted_keys(&int_columns) {
                let idx = schema.add_column(name, ColumnType::Int64);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Int64);
                    // Pad with defaults for existing rows
                    if let ColumnData::Int64(v) = &mut col {
                        v.resize(existing_row_count, 0);
                    }
                    columns.push(col);
                    // Mark all existing rows as NULL for new column
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&float_columns) {
                let idx = schema.add_column(name, ColumnType::Float64);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Float64);
                    if let ColumnData::Float64(v) = &mut col {
                        v.resize(existing_row_count, 0.0);
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&string_columns) {
                let idx = schema.add_column(name, ColumnType::String);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::String);
                    // Pad with empty strings for existing rows
                    if let ColumnData::String { offsets, .. } = &mut col {
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&binary_columns) {
                let idx = schema.add_column(name, ColumnType::Binary);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Binary);
                    if let ColumnData::Binary { offsets, .. } = &mut col {
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&fixedlist_columns) {
                let idx = schema.add_column(name, ColumnType::FixedList);
                col_name_to_idx.insert(name.clone(), idx);
                let actual_type = schema
                    .columns
                    .get(idx)
                    .map(|(_, t)| *t)
                    .unwrap_or(ColumnType::FixedList);
                while columns.len() <= idx {
                    let col = ColumnData::new(actual_type);
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&blob_columns) {
                let idx = schema.add_column(name, ColumnType::Blob);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Blob);
                    if let ColumnData::Binary { offsets, .. } = &mut col {
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&bool_columns) {
                let idx = schema.add_column(name, ColumnType::Bool);
                col_name_to_idx.insert(name.clone(), idx);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Bool);
                    if let ColumnData::Bool { len, .. } = &mut col {
                        *len = existing_row_count;
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
        }

        // Fixed-size vector columns have one established dimension for the
        // whole table: the physical layout is a fixed stride, so appending a
        // row with a different dimension would misalign every following row.
        // Validate the whole batch up front, before any column is mutated.
        for (name, values) in &fixedlist_columns {
            let Some(expected) = self.established_vector_dim(name)? else {
                continue;
            };
            for (row, value) in values.iter().enumerate() {
                if value.is_empty() {
                    // An omitted column arrives as an empty row (SQL INSERT
                    // that does not mention it); it appends no bytes and is
                    // not a dimension mismatch.
                    continue;
                }
                let got = value.len() / 4;
                if got != expected as usize {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "column '{name}' stores {expected}-dimension vectors; row {row} has {got}"
                        ),
                    ));
                }
            }
        }

        // Append IDs
        self.ids.write().extend_from_slice(&ids);

        // Append column data
        {
            let schema = self.schema.read();
            let mut columns = self.columns.write();

            for (name, values) in int_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_i64(&values);
                }
            }
            for (name, values) in float_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_f64(&values);
                }
            }
            for (name, values) in string_columns {
                if let Some(idx) = schema.get_index(&name) {
                    // StringDict columns are pre-initialized from schema type but push_string
                    // only works on String variant; convert in-place before appending.
                    if matches!(columns[idx], ColumnData::StringDict { .. }) {
                        columns[idx] = ColumnData::new(ColumnType::String);
                    }
                    for v in &values {
                        columns[idx].push_string(v);
                    }
                }
            }
            for (name, values) in binary_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        columns[idx].push_bytes(v);
                    }
                }
            }
            for (name, values) in fixedlist_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        match &mut columns[idx] {
                            ColumnData::Float16List { .. } => {
                                columns[idx].push_float16_list_from_f32(v)
                            }
                            ColumnData::QuantizedList { .. } => {
                                columns[idx].push_quantized_list_from_f32(v)?
                            }
                            _ => columns[idx].push_fixed_list(v),
                        }
                    }
                }
            }
            for (name, values) in blob_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        columns[idx].push_bytes(v);
                    }
                }
            }
            for (name, values) in bool_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in values {
                        columns[idx].push_bool(v);
                    }
                }
            }
        }

        // Columns this write carried no value for: pad the slot and mark the rows
        // NULL. The bucket appenders only touch columns that have data, so a
        // column whose value type did not match (or that the row omitted) stayed
        // short — and the row-group writer then published the type's default,
        // `0` / `0.0` / `false`, as a real value on the point-lookup path while
        // scans reported NULL. The check is a length comparison per column, so a
        // write that fills every column pays nothing beyond it.
        {
            let expected_len = self.ids.read().len();
            // Rows this write appended start here, for the null positions below.
            let base_row = expected_len - row_count;
            let mut nulls = self.nulls.write();
            let mut columns = self.columns.write();
            let schema = self.schema.read();
            for (col_idx, _) in schema.columns.iter().enumerate() {
                let Some(column) = columns.get_mut(col_idx) else {
                    continue;
                };
                let produced = column.len();
                if produced >= expected_len {
                    continue;
                }
                for _ in produced..expected_len {
                    push_default_value(column);
                }
                if nulls.len() <= col_idx {
                    nulls.resize(col_idx + 1, Vec::new());
                }
                let bitmap = &mut nulls[col_idx];
                for row_idx in produced..expected_len {
                    let byte_idx = row_idx / 8;
                    while bitmap.len() <= byte_idx {
                        bitmap.push(0);
                    }
                    bitmap[byte_idx] |= 1 << (row_idx % 8);
                }
            }
            drop(schema);
            drop(columns);

            for (col_name, is_null_vec) in null_positions {
                if let Some(&col_idx) = col_name_to_idx.get(&col_name) {
                    if col_idx < nulls.len() {
                        // Extend null bitmap for this column
                        let null_bitmap = &mut nulls[col_idx];
                        for (i, &is_null) in is_null_vec.iter().enumerate() {
                            if is_null {
                                let row_idx = base_row + i;
                                let byte_idx = row_idx / 8;
                                let bit_idx = row_idx % 8;
                                while null_bitmap.len() <= byte_idx {
                                    null_bitmap.push(0);
                                }
                                null_bitmap[byte_idx] |= 1 << bit_idx;
                            }
                        }
                    }
                }
            }
        }

        // Update header
        {
            let mut header = self.header.write();
            header.row_count += row_count as u64;
            header.column_count = self.schema.read().column_count() as u32;
            header.modified_at = chrono::Utc::now().timestamp();
        }

        // Update id_to_idx mapping only if it's already built
        {
            let ids_guard = self.ids.read();
            let mut id_to_idx = self.id_to_idx.write();
            if let Some(map) = id_to_idx.as_mut() {
                let start_idx = ids_guard.len() - ids.len();
                for (i, &id) in ids.iter().enumerate() {
                    map.insert(id, start_idx + i);
                }
            }
        }

        // Extend deleted bitmap with zeros for new rows
        {
            let mut deleted = self.deleted.write();
            let new_len = (self.ids.read().len() + 7) / 8;
            deleted.resize(new_len, 0);
        }

        // Update active count (new rows are not deleted)
        self.active_count
            .fetch_add(row_count as u64, Ordering::Relaxed);
        self.record_pending_rows(row_count)?;

        Ok(ids)
    }

    // ========================================================================
    // Delete/Update APIs
    // ========================================================================

    /// Delete a row by ID (soft delete)
    /// Returns true if the row was found and deleted
    pub fn delete(&self, id: u64) -> bool {
        // A row the delta overlay already deleted is gone, and the two deletion
        // records are counted independently: `active_row_count` subtracts both
        // the base tombstone and the delta delete, so re-deleting here removed
        // the row from the count a second time while every read still showed it.
        if self.delta_store.read().is_deleted(id) {
            return false;
        }
        self.ensure_id_index();
        let id_to_idx = self.id_to_idx.read();
        let map = id_to_idx.as_ref().unwrap();
        if let Some(&row_idx) = map.get(&id) {
            drop(id_to_idx); // Release read lock before write
            let mut deleted = self.deleted.write();
            let byte_idx = row_idx / 8;
            let bit_idx = row_idx % 8;

            // Ensure bitmap is large enough
            if byte_idx >= deleted.len() {
                deleted.resize(byte_idx + 1, 0);
            }

            // Only decrement if not already deleted
            let was_deleted = (deleted[byte_idx] >> bit_idx) & 1 == 1;
            if !was_deleted {
                self.active_count.fetch_sub(1, Ordering::Relaxed);
            }

            // Set the deleted bit
            deleted[byte_idx] |= 1 << bit_idx;
            // A row that was already tombstoned is not deleted again, so the
            // caller hears about a no-op instead of a second successful delete.
            !was_deleted
        } else {
            false
        }
    }

    /// Delete an unflushed V4 memtable row in-place.
    ///
    /// This keeps the common OLTP pattern `insert -> delete same row` entirely
    /// inside the warm insert backend instead of creating a DeltaStore delete
    /// that the next append must persist before it can continue.
    pub fn delete_pending_v4_in_memory_row(&self, id: u64) -> bool {
        let pending = self.pending_v4_in_memory_rows();
        if pending == 0 {
            return false;
        }

        let ids = self.ids.read();
        let ids_len = ids.len();
        if ids_len == 0 {
            return false;
        }

        let start = ids_len.saturating_sub(pending);
        let row_idx = if ids[ids_len - 1] == id {
            ids_len - 1
        } else {
            let Some(row_idx) = ids[start..]
                .iter()
                .position(|&row_id| row_id == id)
                .map(|idx| start + idx)
            else {
                return false;
            };
            row_idx
        };
        drop(ids);

        let mut deleted = self.deleted.write();
        let byte_idx = row_idx / 8;
        let bit_idx = row_idx % 8;
        if byte_idx >= deleted.len() {
            deleted.resize(byte_idx + 1, 0);
        }

        let was_deleted = (deleted[byte_idx] >> bit_idx) & 1 == 1;
        if was_deleted {
            return false;
        }

        deleted[byte_idx] |= 1 << bit_idx;
        self.active_count.fetch_sub(1, Ordering::Relaxed);
        crate::storage::epoch::bump(&self.path);
        true
    }

    /// Delete multiple rows by IDs (soft delete)
    /// Returns true if all rows were found and deleted
    pub fn delete_batch(&self, ids: &[u64]) -> bool {
        self.ensure_id_index();
        let id_to_idx = self.id_to_idx.read();
        let map = id_to_idx.as_ref().unwrap();
        let mut deleted = self.deleted.write();
        let mut all_found = true;
        let mut deleted_count = 0u64;

        for &id in ids {
            if let Some(&row_idx) = map.get(&id) {
                let byte_idx = row_idx / 8;
                let bit_idx = row_idx % 8;

                if byte_idx >= deleted.len() {
                    deleted.resize(byte_idx + 1, 0);
                }

                // Only count if not already deleted
                let was_deleted = (deleted[byte_idx] >> bit_idx) & 1 == 1;
                if !was_deleted {
                    deleted_count += 1;
                }

                deleted[byte_idx] |= 1 << bit_idx;
            } else {
                all_found = false;
            }
        }

        // Update active count
        if deleted_count > 0 {
            self.active_count
                .fetch_sub(deleted_count, Ordering::Relaxed);
        }

        all_found
    }

    /// Check if a row is deleted
    pub fn is_deleted(&self, row_idx: usize) -> bool {
        let deleted = self.deleted.read();
        let byte_idx = row_idx / 8;
        let bit_idx = row_idx % 8;

        if byte_idx < deleted.len() {
            (deleted[byte_idx] >> bit_idx) & 1 == 1
        } else {
            false
        }
    }

    /// Check if an ID exists and is not deleted
    /// Also checks delta file for IDs not yet merged into base
    pub fn exists(&self, id: u64) -> bool {
        if self.delta_store.read().is_deleted(id) {
            return false;
        }
        // First check base file IDs
        self.ensure_id_index();
        let id_to_idx = self.id_to_idx.read();
        let map = id_to_idx.as_ref().unwrap();
        if let Some(&row_idx) = map.get(&id) {
            if !self.is_deleted(row_idx) {
                return true;
            }
        }

        // Check delta file for IDs not yet merged
        if let Ok(Some((delta_ids, _))) = self.read_delta_data() {
            return delta_ids.contains(&id);
        }

        false
    }

    /// Get row index for an ID (None if not found or deleted)
    pub fn get_row_idx(&self, id: u64) -> Option<usize> {
        if self.delta_store.read().is_deleted(id) {
            return None;
        }
        self.ensure_id_index();
        let id_to_idx = self.id_to_idx.read();
        let map = id_to_idx.as_ref().unwrap();
        if let Some(&row_idx) = map.get(&id) {
            if !self.is_deleted(row_idx) {
                Some(row_idx)
            } else {
                None
            }
        } else {
            None
        }
    }

    /// OPTIMIZED: Read a single row by ID using O(1) index lookup.
    /// Returns HashMap of column_name -> ColumnData (single element).
    /// Supports both in-memory and mmap-only paths.
    pub fn read_row_by_id(
        &self,
        id: u64,
        column_names: Option<&[&str]>,
    ) -> io::Result<Option<HashMap<String, ColumnData>>> {

        let is_v4 = self.is_v4_format();

        let schema = self.schema.read();
        let cols_to_read: Vec<(usize, String, ColumnType)> = if let Some(names) = column_names {
            names
                .iter()
                .filter_map(|&name| {
                    if name == "_id" {
                        None
                    } else {
                        schema
                            .get_index(name)
                            .map(|idx| (idx, name.to_string(), schema.columns[idx].1))
                    }
                })
                .collect()
        } else {
            schema
                .columns
                .iter()
                .enumerate()
                .map(|(idx, (name, dtype))| (idx, name.clone(), *dtype))
                .collect()
        };
        let total_rows = self.header.read().row_count as usize;
        drop(schema);

        let mut result = HashMap::new();
        let include_id = column_names
            .map(|cols| cols.contains(&"_id"))
            .unwrap_or(true);
        if include_id {
            result.insert("_id".to_string(), ColumnData::Int64(vec![id as i64]));
        }

        if is_v4 && !self.has_v4_in_memory_data() {
            // MMAP PATH: direct max_id scan + binary search — no full ID array load
            let col_indices: Vec<usize> = cols_to_read.iter().map(|(idx, _, _)| *idx).collect();
            if let Some(footer) = self.get_or_load_footer()? {
                // Find RG via max_id + binary search within sorted RG ID array
                let file_guard = self.file.read();
                let file = file_guard
                    .as_ref()
                    .ok_or_else(|| err_not_conn("File not open"))?;
                let mut mmap_guard = self.mmap_cache.write();
                let mmap_ref = mmap_guard.get_or_create(file)?;
                let mut found_rg_i: Option<usize> = None;
                let mut local_idx_found = 0usize;
                if let Some(rg_i) = find_row_group_for_id(&footer.row_groups, id) {
                    let rg_meta = &footer.row_groups[rg_i];
                    let rg_rows = rg_meta.row_count as usize;
                    let rg_end = (rg_meta.offset + rg_meta.data_size) as usize;
                    if rg_end <= mmap_ref.len() {
                        let rg_bytes = &mmap_ref[rg_meta.offset as usize..rg_end];
                        let cflag = if rg_bytes.len() >= 32 {
                            rg_bytes[28]
                        } else {
                            RG_COMPRESS_NONE
                        };
                        let dec = self.decompressed_rg_body(
                            rg_meta.offset,
                            rg_meta.offset + rg_meta.data_size,
                            cflag,
                            rg_bytes.get(32..).unwrap_or(&[]),
                        )?;
                        let body = dec.as_deref().map_or(rg_bytes.get(32..).unwrap_or(&[]), |body| body.as_slice());
                        let id_encoding = rg_bytes.get(30).copied().unwrap_or(RG_IDS_PLAIN);
                        let id_section_len = rg_id_section_len(rg_rows, id_encoding);
                        if id_section_len <= body.len() {
                            let local_idx = if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                                id.checked_sub(rg_meta.min_id).and_then(|offset| {
                                    (offset < rg_rows as u64).then_some(offset as usize)
                                })
                            } else {
                                bytes_as_u64_slice(&body[..id_section_len], rg_rows)
                                    .binary_search(&id)
                                    .ok()
                            };
                            if let Some(idx) = local_idx {
                                found_rg_i = Some(rg_i);
                                local_idx_found = idx;
                            }
                        }
                    }
                }
                drop(mmap_guard);
                drop(file_guard);
                if let Some(rg_i) = found_rg_i {
                    let local_idx = local_idx_found;
                    // Create a single-RG footer view for scan
                    let single_rg_footer = V4Footer {
                        schema: footer.schema.clone(),
                        row_groups: vec![footer.row_groups[rg_i].clone()],
                        zone_maps: if rg_i < footer.zone_maps.len() {
                            vec![footer.zone_maps[rg_i].clone()]
                        } else {
                            vec![]
                        },
                        col_offsets: if rg_i < footer.col_offsets.len() {
                            vec![footer.col_offsets[rg_i].clone()]
                        } else {
                            vec![]
                        },
                        chunk_tables: std::sync::Arc::new(if rg_i < footer.chunk_tables.len() {
                            vec![footer.chunk_tables[rg_i].clone()]
                        } else {
                            vec![]
                        }),
                    };
                    let (scanned, _del, col_nulls) =
                        self.scan_columns_mmap_with_nulls(&col_indices, &single_rg_footer)?;
                    let local_indices = vec![local_idx];
                    for (out_pos, (_, col_name, _)) in cols_to_read.iter().enumerate() {
                        if out_pos < scanned.len() {
                            let mut col = scanned[out_pos].clone();
                            if out_pos < col_nulls.len() && !col_nulls[out_pos].is_empty() {
                                col.apply_null_bitmap(&col_nulls[out_pos]);
                            }
                            result.insert(col_name.clone(), col.filter_by_indices(&local_indices));
                        }
                    }
                }
            }
        } else {
            let row_idx = match self.get_row_idx(id) {
                Some(idx) => idx,
                None => return Ok(None),
            };
            let indices = vec![row_idx];
            for (col_idx, col_name, col_type) in cols_to_read {
                let col_data = self
                    .read_column_scattered_auto(col_idx, col_type, &indices, total_rows, is_v4)?;
                result.insert(col_name, col_data);
            }
        }

        Ok(Some(result))
    }

    /// Zero-syscall RCIX point lookup using user-space page cache.
    /// Reads file bytes via cached heap pages (pread on miss), avoiding repeated macOS
    /// mmap soft page faults (~21µs each). After warmup, all accesses hit the heap cache
    /// (~50ns each) — no page table involvement.
    fn read_compact_string_dict_value(
        &self,
        data_base: u64,
        local_idx: usize,
    ) -> io::Result<crate::data::Value> {
        use crate::data::Value;

        let mut header = [0u8; 17];
        self.read_cached_bytes(data_base, &mut header)?;
        let row_count = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
        let dict_size = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        let index_width = header[16] as usize;
        if local_idx >= row_count {
            return Ok(Value::Null);
        }
        if !matches!(index_width, 1 | 2 | 4) {
            return Err(err_data("StringDict: invalid compact index width"));
        }
        let mut index_bytes = [0u8; 4];
        self.read_cached_bytes(
            data_base + (17 + local_idx * index_width) as u64,
            &mut index_bytes[..index_width],
        )?;
        let dict_index = match index_width {
            1 => index_bytes[0] as usize,
            2 => u16::from_le_bytes(index_bytes[..2].try_into().unwrap()) as usize,
            _ => u32::from_le_bytes(index_bytes) as usize,
        };
        if dict_index == 0 || dict_index >= dict_size {
            return Ok(Value::Null);
        }
        let dict_offsets_start = 17 + row_count * index_width;
        let mut offsets = [0u8; 8];
        self.read_cached_bytes(
            data_base + (dict_offsets_start + (dict_index - 1) * 4) as u64,
            &mut offsets,
        )?;
        let start = u32::from_le_bytes(offsets[..4].try_into().unwrap()) as usize;
        let end = u32::from_le_bytes(offsets[4..].try_into().unwrap()) as usize;
        if start > end {
            return Ok(Value::Null);
        }
        let dict_data_start = dict_offsets_start + dict_size * 4 + 8;
        let mut value = vec![0u8; end - start];
        self.read_cached_bytes(data_base + (dict_data_start + start) as u64, &mut value)?;
        Ok(Value::String(
            std::str::from_utf8(&value).unwrap_or("").to_string(),
        ))
    }

    fn read_float_dict_value(
        &self,
        data_base: u64,
        local_idx: usize,
    ) -> io::Result<crate::data::Value> {
        use crate::data::Value;

        let mut header = [0u8; 13];
        self.read_cached_bytes(data_base, &mut header)?;
        let row_count = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
        let dict_size = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let index_width = header[12] as usize;
        if local_idx >= row_count || !matches!(index_width, 1 | 2) {
            return Ok(Value::Null);
        }
        let mut index_bytes = [0u8; 2];
        self.read_cached_bytes(
            data_base + (13 + local_idx * index_width) as u64,
            &mut index_bytes[..index_width],
        )?;
        let index = if index_width == 1 {
            index_bytes[0] as usize
        } else {
            u16::from_le_bytes(index_bytes) as usize
        };
        if index >= dict_size {
            return Ok(Value::Null);
        }
        let mut value = [0u8; 8];
        self.read_cached_bytes(
            data_base + (13 + row_count * index_width + index * 8) as u64,
            &mut value,
        )?;
        Ok(Value::Float64(f64::from_le_bytes(value)))
    }

    /// Whether the RCIX point-read lane can serve `id` from the base file.
    ///
    /// `retrieve_rcix` reports both "row absent" and "lane unavailable" as
    /// `None`. Point-read callers have to tell them apart: an absent row is the
    /// final answer, while an unavailable lane (a compressed row group, an
    /// unknown encoding version, or no RCIX directory) must fall back to the
    /// decoding reader (`read_row_by_id`) instead of degrading the SQL fast path
    /// to a full table scan.
    pub(crate) fn point_read_lane_available(&self, id: u64) -> io::Result<bool> {
        if self.v4_footer.read().is_none() {
            let _ = self.get_or_load_footer()?;
        }
        let (rg_offset, lane_ready) = {
            let fg = self.v4_footer.read();
            let footer = match fg.as_ref() {
                Some(f) => f,
                None => return Ok(true),
            };
            match find_row_group_for_id(&footer.row_groups, id) {
                // No group covers the id: the lane is fine, the row is absent.
                None => return Ok(true),
                Some(rg_i) => (
                    footer.row_groups[rg_i].offset,
                    rg_i < footer.col_offsets.len() && !footer.col_offsets[rg_i].is_empty(),
                ),
            }
        };
        if !lane_ready {
            return Ok(false);
        }
        let mut rg_hdr = [0u8; 32];
        self.read_cached_bytes(rg_offset, &mut rg_hdr)?;
        Ok(rg_hdr[28] == RG_COMPRESS_NONE && rg_hdr[29] == RG_ENCODING_VERSION)
    }

    pub(crate) fn retrieve_rcix(
        &self,
        id: u64,
    ) -> io::Result<Option<Vec<(String, crate::data::Value)>>> {
        use crate::data::Value;
        // Freshly opened mmap backends load the footer lazily. Reading the
        // cache directly before initialization makes every valid ID look
        // absent, so ensure it is populated before the lock-only fast path.
        if self.v4_footer.read().is_none() {
            let _ = self.get_or_load_footer()?;
        }
        // Extract only the fields we need — avoids cloning the full footer
        // (zone_maps, all row_groups, all col_offsets for every RG, schema strings).
        let (rg_offset, rg_rows, rg_min_id, col_offsets_rg, col_schema) = {
            let fg = self.v4_footer.read();
            let footer = match fg.as_ref() {
                Some(f) => f,
                None => return Ok(None),
            };
            let rg_i = match find_row_group_for_id(&footer.row_groups, id) {
                Some(i) => i,
                None => return Ok(None),
            };
            let rg_meta = &footer.row_groups[rg_i];
            if rg_i >= footer.col_offsets.len() {
                return Ok(None);
            }
            // A Row Group written before a footer-only `ALTER TABLE ADD COLUMN`
            // carries fewer per-column offsets than the schema. Those trailing
            // columns simply have no value in this group — they must read back as
            // NULL, not make the whole point lookup report "no such row".
            let col_offsets_rg: Vec<u32> = footer.col_offsets[rg_i].clone();
            let col_schema: Vec<(String, ColumnType)> = footer.schema.columns.clone();
            (
                rg_meta.offset,
                rg_meta.row_count as usize,
                rg_meta.min_id,
                col_offsets_rg,
                col_schema,
            )
        };

        let col_count = col_schema.len();
        // Read RG header (32 bytes) to check compression + encoding version
        let mut rg_hdr = [0u8; 32];
        self.read_cached_bytes(rg_offset, &mut rg_hdr)?;
        if rg_hdr[29] > RG_CHUNKED_ENCODING_VERSION {
            return Err(err_data(format!(
                "row group encoding version {} is newer than this build supports ({})",
                rg_hdr[29], RG_CHUNKED_ENCODING_VERSION
            )));
        }
        if rg_hdr[28] != RG_COMPRESS_NONE || rg_hdr[29] != RG_ENCODING_VERSION {
            return Ok(None);
        }

        let body_base = rg_offset + 32;
        let null_bitmap_len = (rg_rows + 7) / 8;
        let id_encoding = rg_hdr[30];
        let id_section_len = rg_id_section_len(rg_rows, id_encoding);

        // O(1) local_idx: direct guess then verify
        let guess = (id.saturating_sub(rg_min_id)) as usize;
        let local_idx = if guess < rg_rows {
            if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                guess
            } else {
                let mut id_buf = [0u8; 8];
                self.read_cached_bytes(body_base + (guess * 8) as u64, &mut id_buf)?;
                if u64::from_le_bytes(id_buf) == id {
                    guess
                } else {
                    let mut ids_buf = vec![0u8; id_section_len];
                    self.read_cached_bytes(body_base, &mut ids_buf)?;
                    let ids_cow = bytes_as_u64_slice(&ids_buf, rg_rows);
                    match ids_cow.binary_search(&id) {
                        Ok(i) => i,
                        Err(_) => return Ok(None),
                    }
                }
            }
        } else if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
            // Contiguous IDs are fully described by the guess, so an out-of-range
            // guess means the row is genuinely absent.
            return Ok(None);
        } else {
            // The guess only holds when the group's IDs are contiguous. A group can
            // hold a sparse ID set (a rewrite after deletes leaves gaps), so search
            // the ID section instead of giving up — the row may well be in it.
            let mut ids_buf = vec![0u8; id_section_len];
            self.read_cached_bytes(body_base, &mut ids_buf)?;
            let ids_cow = bytes_as_u64_slice(&ids_buf, rg_rows);
            match ids_cow.binary_search(&id) {
                Ok(i) => i,
                Err(_) => return Ok(None),
            }
        };

        // Deletion check
        let mut del_buf = [0u8; 1];
        self.read_cached_bytes(
            body_base + (id_section_len + local_idx / 8) as u64,
            &mut del_buf,
        )?;
        if (del_buf[0] >> (local_idx % 8)) & 1 == 1 {
            return Ok(None);
        }

        let col_offsets = &col_offsets_rg;
        // Use col_schema as schema reference (already cloned above)
        let mut result = Vec::with_capacity(col_count + 1);
        result.push(("_id".to_string(), Value::Int64(id as i64)));

        let columns_in_group = col_offsets.len().min(col_count);
        for col_idx in 0..col_count {
            let col_name = col_schema[col_idx].0.clone();
            if col_idx >= columns_in_group {
                // Schema evolution: this Row Group predates the column.
                result.push((col_name, Value::Null));
                continue;
            }
            let col_type = col_schema[col_idx].1;
            let col_start = col_offsets[col_idx] as usize;

            // Null bit
            let mut null_buf = [0u8; 1];
            self.read_cached_bytes(
                body_base + (col_start + local_idx / 8) as u64,
                &mut null_buf,
            )?;
            if (null_buf[0] >> (local_idx % 8)) & 1 == 1 {
                result.push((col_name, Value::Null));
                continue;
            }

            // Encoding byte
            let enc_off = body_base + (col_start + null_bitmap_len) as u64;
            let mut enc_buf = [0u8; 1];
            self.read_cached_bytes(enc_off, &mut enc_buf)?;
            let encoding = enc_buf[0];

            // data_bytes base = col_start + null_bitmap_len + 1 (skip encoding byte)
            let data_base = body_base + (col_start + null_bitmap_len + 1) as u64;

            let val = match (encoding, col_type) {
                (
                    COL_ENCODING_PLAIN,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    let mut v = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 8) as u64, &mut v)?;
                    Value::Int64(i64::from_le_bytes(v))
                }
                (COL_ENCODING_PLAIN, ColumnType::Float64 | ColumnType::Float32) => {
                    let mut v = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 8) as u64, &mut v)?;
                    Value::Float64(f64::from_le_bytes(v))
                }
                (COL_ENCODING_PLAIN_F32, ColumnType::Float32) => {
                    // V5 narrow payload: [count:u64][f32 value]..., four bytes
                    // per row. Widened back to f64 like every other read lane.
                    let mut v = [0u8; 4];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut v)?;
                    Value::Float64(f32::from_le_bytes(v) as f64)
                }
                (COL_ENCODING_FLOAT_DICTIONARY, ColumnType::Float64 | ColumnType::Float32) => {
                    self.read_float_dict_value(data_base, local_idx)?
                }
                (COL_ENCODING_PLAIN, ColumnType::Bool) => {
                    let mut v = [0u8; 1];
                    self.read_cached_bytes(data_base + (8 + local_idx / 8) as u64, &mut v)?;
                    Value::Bool((v[0] >> (local_idx % 8)) & 1 == 1)
                }
                (COL_ENCODING_PLAIN, ColumnType::String) => {
                    let mut count_buf = [0u8; 8];
                    self.read_cached_bytes(data_base, &mut count_buf)?;
                    let count = u64::from_le_bytes(count_buf) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut se_buf)?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = 8 + (count + 1) * 4 + 8;
                    let mut str_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut str_buf)?;
                    Value::String(std::str::from_utf8(&str_buf).unwrap_or("").to_string())
                }
                (COL_ENCODING_PLAIN, ColumnType::Binary | ColumnType::Blob | ColumnType::Uuid | ColumnType::Decimal128 | ColumnType::List) => {
                    let mut count_buf = [0u8; 8];
                    self.read_cached_bytes(data_base, &mut count_buf)?;
                    let count = u64::from_le_bytes(count_buf) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut se_buf)?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = 8 + (count + 1) * 4 + 8;
                    let mut bin_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut bin_buf)?;
                    if col_type == ColumnType::Blob {
                        Value::Blob(self.read_blob_value(&bin_buf)?)
                    } else if col_type == ColumnType::List {
                        list_row_value(&bin_buf)
                    } else {
                        Value::Binary(bin_buf)
                    }
                }
                (COL_ENCODING_COMPACT_DICTIONARY, ColumnType::StringDict) => {
                    self.read_compact_string_dict_value(data_base, local_idx)?
                }
                (COL_ENCODING_PLAIN, ColumnType::StringDict) => {
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let row_count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let dict_size = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= row_count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut idx_buf = [0u8; 4];
                    self.read_cached_bytes(data_base + (16 + local_idx * 4) as u64, &mut idx_buf)?;
                    let dict_idx = u32::from_le_bytes(idx_buf) as usize;
                    if dict_idx == 0 {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let di = dict_idx - 1;
                    if di >= dict_size {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dict_off_start = 16 + row_count * 4;
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(
                        data_base + (dict_off_start + di * 4) as u64,
                        &mut se_buf,
                    )?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = dict_off_start + dict_size * 4 + 8;
                    let mut str_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut str_buf)?;
                    Value::String(std::str::from_utf8(&str_buf).unwrap_or("").to_string())
                }
                (
                    COL_ENCODING_BITPACK,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    // BitPack format: [count:u64][bit_width:u8][min_value:i64][packed_bits...]
                    // BitPack format: [count:u64][bit_width:u8][min_value:i64][packed_bits...]
                    match self.read_bitpack_i64_at(data_base, local_idx)? {
                        Some(value) => Value::Int64(value),
                        None => {
                            result.push((col_name, Value::Null));
                            continue;
                        }
                    }
                }
                (
                    COL_ENCODING_RLE,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    // RLE format: [count:u64][num_runs:u64][(value:i64, run_len:u32) × num_runs]
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let num_runs = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut cumulative = 0usize;
                    let mut found = Value::Null;
                    for run_i in 0..num_runs {
                        let mut rb = [0u8; 12];
                        self.read_cached_bytes(data_base + 16 + (run_i * 12) as u64, &mut rb)?;
                        let run_val = i64::from_le_bytes(rb[0..8].try_into().unwrap());
                        let run_len = u32::from_le_bytes(rb[8..12].try_into().unwrap()) as usize;
                        cumulative += run_len;
                        if local_idx < cumulative {
                            found = Value::Int64(run_val);
                            break;
                        }
                    }
                    found
                }
                (COL_ENCODING_RLE_BOOL, ColumnType::Bool) => {
                    // Bool RLE: [count:u64][num_runs:u64][(value:u8, run_len:u32) × num_runs]
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let num_runs = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut cumulative = 0usize;
                    let mut found = Value::Null;
                    for run_i in 0..num_runs {
                        let mut rb = [0u8; 5];
                        self.read_cached_bytes(data_base + 16 + (run_i * 5) as u64, &mut rb)?;
                        let run_val = rb[0] != 0;
                        let run_len = u32::from_le_bytes(rb[1..5].try_into().unwrap()) as usize;
                        cumulative += run_len;
                        if local_idx < cumulative {
                            found = Value::Bool(run_val);
                            break;
                        }
                    }
                    found
                }
                (
                    COL_ENCODING_PLAIN,
                    ColumnType::FixedList | ColumnType::Float16List,
                ) => {
                    // [count:u64][dim:u32][raw rows]: read the header plus the one
                    // row's bytes instead of materializing the whole vector column.
                    let mut hdr = [0u8; 12];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let dim = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                    let width = match col_type {
                        ColumnType::Float16List | ColumnType::BFloat16List => dim * 2,
                        _ => dim * 4,
                    };
                    if local_idx >= count || width == 0 {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut buf = vec![0u8; width];
                    self.read_cached_bytes(data_base + (12 + local_idx * width) as u64, &mut buf)?;
                    Value::FixedList(buf)
                }
                _ => {
                    // Unknown encoding: fall back to read_row_by_id_values
                    return Ok(None);
                }
            };
            result.push((col_name, val));
        }
        Ok(Some(result))
    }

    /// Projected RCIX point lookup: reads only the requested columns.
    /// This keeps `WHERE col = 'x' LIMIT 1` fast even when the query projects a subset of fields.
    pub(crate) fn retrieve_rcix_projected(
        &self,
        id: u64,
        column_names: &[&str],
    ) -> io::Result<Option<Vec<(String, crate::data::Value)>>> {
        use crate::data::Value;

        let include_id = column_names.contains(&"_id");
        let requested_cols: Vec<&str> = column_names
            .iter()
            .copied()
            .filter(|name| *name != "_id")
            .collect();

        let (rg_offset, rg_rows, rg_min_id, selected_cols) = {
            let fg = self.v4_footer.read();
            let footer = match fg.as_ref() {
                Some(f) => f,
                None => return Ok(None),
            };
            let rg_i = match find_row_group_for_id(&footer.row_groups, id) {
                Some(i) => i,
                None => return Ok(None),
            };
            let rg_meta = &footer.row_groups[rg_i];
            let rg_col_offsets = match footer.col_offsets.get(rg_i) {
                Some(offsets) => offsets,
                None => return Ok(None),
            };
            let mut selected_cols = Vec::with_capacity(requested_cols.len());
            for &col_name in &requested_cols {
                let col_idx = match footer.schema.get_index(col_name) {
                    Some(idx) => idx,
                    None => continue,
                };
                if col_idx >= rg_col_offsets.len() {
                    return Ok(None);
                }
                selected_cols.push((
                    col_name.to_string(),
                    footer.schema.columns[col_idx].1,
                    rg_col_offsets[col_idx] as usize,
                ));
            }
            (
                rg_meta.offset,
                rg_meta.row_count as usize,
                rg_meta.min_id,
                selected_cols,
            )
        };

        let mut rg_hdr = [0u8; 32];
        self.read_cached_bytes(rg_offset, &mut rg_hdr)?;
        if rg_hdr[29] > RG_CHUNKED_ENCODING_VERSION {
            return Err(err_data(format!(
                "row group encoding version {} is newer than this build supports ({})",
                rg_hdr[29], RG_CHUNKED_ENCODING_VERSION
            )));
        }
        if rg_hdr[28] != RG_COMPRESS_NONE || rg_hdr[29] != RG_ENCODING_VERSION {
            return Ok(None);
        }

        let body_base = rg_offset + 32;
        let null_bitmap_len = (rg_rows + 7) / 8;
        let id_encoding = rg_hdr[30];
        let id_section_len = rg_id_section_len(rg_rows, id_encoding);

        let guess = (id.saturating_sub(rg_min_id)) as usize;
        let local_idx = if guess < rg_rows {
            if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                guess
            } else {
                let mut id_buf = [0u8; 8];
                self.read_cached_bytes(body_base + (guess * 8) as u64, &mut id_buf)?;
                if u64::from_le_bytes(id_buf) == id {
                    guess
                } else {
                    let mut ids_buf = vec![0u8; id_section_len];
                    self.read_cached_bytes(body_base, &mut ids_buf)?;
                    let ids_cow = bytes_as_u64_slice(&ids_buf, rg_rows);
                    match ids_cow.binary_search(&id) {
                        Ok(i) => i,
                        Err(_) => return Ok(None),
                    }
                }
            }
        } else if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
            // Contiguous IDs are fully described by the guess, so an out-of-range
            // guess means the row is genuinely absent.
            return Ok(None);
        } else {
            // The guess only holds when the group's IDs are contiguous. A rewrite
            // after deletes leaves gaps, so search the ID section instead of giving
            // up — the row may well be in it.
            let mut ids_buf = vec![0u8; id_section_len];
            self.read_cached_bytes(body_base, &mut ids_buf)?;
            let ids_cow = bytes_as_u64_slice(&ids_buf, rg_rows);
            match ids_cow.binary_search(&id) {
                Ok(i) => i,
                Err(_) => return Ok(None),
            }
        };

        let mut del_buf = [0u8; 1];
        self.read_cached_bytes(
            body_base + (id_section_len + local_idx / 8) as u64,
            &mut del_buf,
        )?;
        if (del_buf[0] >> (local_idx % 8)) & 1 == 1 {
            return Ok(None);
        }

        let mut result = Vec::with_capacity(selected_cols.len() + usize::from(include_id));
        if include_id {
            result.push(("_id".to_string(), Value::Int64(id as i64)));
        }

        for (col_name, col_type, col_start) in selected_cols {
            let mut null_buf = [0u8; 1];
            self.read_cached_bytes(
                body_base + (col_start + local_idx / 8) as u64,
                &mut null_buf,
            )?;
            if (null_buf[0] >> (local_idx % 8)) & 1 == 1 {
                result.push((col_name, Value::Null));
                continue;
            }

            let enc_off = body_base + (col_start + null_bitmap_len) as u64;
            let mut enc_buf = [0u8; 1];
            self.read_cached_bytes(enc_off, &mut enc_buf)?;
            let encoding = enc_buf[0];
            let data_base = body_base + (col_start + null_bitmap_len + 1) as u64;

            let val = match (encoding, col_type) {
                (
                    COL_ENCODING_PLAIN,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    let mut v = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 8) as u64, &mut v)?;
                    Value::Int64(i64::from_le_bytes(v))
                }
                (COL_ENCODING_PLAIN, ColumnType::Float64 | ColumnType::Float32) => {
                    let mut v = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 8) as u64, &mut v)?;
                    Value::Float64(f64::from_le_bytes(v))
                }
                (COL_ENCODING_PLAIN_F32, ColumnType::Float32) => {
                    // V5 narrow payload: [count:u64][f32 value]..., four bytes
                    // per row. Widened back to f64 like every other read lane.
                    let mut v = [0u8; 4];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut v)?;
                    Value::Float64(f32::from_le_bytes(v) as f64)
                }
                (COL_ENCODING_FLOAT_DICTIONARY, ColumnType::Float64 | ColumnType::Float32) => {
                    self.read_float_dict_value(data_base, local_idx)?
                }
                (COL_ENCODING_PLAIN, ColumnType::Bool) => {
                    let mut v = [0u8; 1];
                    self.read_cached_bytes(data_base + (8 + local_idx / 8) as u64, &mut v)?;
                    Value::Bool((v[0] >> (local_idx % 8)) & 1 == 1)
                }
                (COL_ENCODING_PLAIN, ColumnType::String) => {
                    let mut count_buf = [0u8; 8];
                    self.read_cached_bytes(data_base, &mut count_buf)?;
                    let count = u64::from_le_bytes(count_buf) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut se_buf)?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = 8 + (count + 1) * 4 + 8;
                    let mut str_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut str_buf)?;
                    Value::String(std::str::from_utf8(&str_buf).unwrap_or("").to_string())
                }
                (COL_ENCODING_PLAIN, ColumnType::Binary | ColumnType::Blob | ColumnType::Uuid | ColumnType::Decimal128 | ColumnType::List) => {
                    let mut count_buf = [0u8; 8];
                    self.read_cached_bytes(data_base, &mut count_buf)?;
                    let count = u64::from_le_bytes(count_buf) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(data_base + (8 + local_idx * 4) as u64, &mut se_buf)?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = 8 + (count + 1) * 4 + 8;
                    let mut bin_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut bin_buf)?;
                    if col_type == ColumnType::Blob {
                        Value::Blob(self.read_blob_value(&bin_buf)?)
                    } else if col_type == ColumnType::List {
                        list_row_value(&bin_buf)
                    } else {
                        Value::Binary(bin_buf)
                    }
                }
                (COL_ENCODING_COMPACT_DICTIONARY, ColumnType::StringDict) => {
                    self.read_compact_string_dict_value(data_base, local_idx)?
                }
                (COL_ENCODING_PLAIN, ColumnType::StringDict) => {
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let row_count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let dict_size = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= row_count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut idx_buf = [0u8; 4];
                    self.read_cached_bytes(data_base + (16 + local_idx * 4) as u64, &mut idx_buf)?;
                    let dict_idx = u32::from_le_bytes(idx_buf) as usize;
                    if dict_idx == 0 {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let di = dict_idx - 1;
                    if di >= dict_size {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dict_off_start = 16 + row_count * 4;
                    let mut se_buf = [0u8; 8];
                    self.read_cached_bytes(
                        data_base + (dict_off_start + di * 4) as u64,
                        &mut se_buf,
                    )?;
                    let s = u32::from_le_bytes(se_buf[0..4].try_into().unwrap()) as usize;
                    let e = u32::from_le_bytes(se_buf[4..8].try_into().unwrap()) as usize;
                    if s > e {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let dd_start = dict_off_start + dict_size * 4 + 8;
                    let mut str_buf = vec![0u8; e - s];
                    self.read_cached_bytes(data_base + (dd_start + s) as u64, &mut str_buf)?;
                    Value::String(std::str::from_utf8(&str_buf).unwrap_or("").to_string())
                }
                (
                    COL_ENCODING_BITPACK,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    // BitPack format: [count:u64][bit_width:u8][min_value:i64][packed_bits...]
                    match self.read_bitpack_i64_at(data_base, local_idx)? {
                        Some(value) => Value::Int64(value),
                        None => {
                            result.push((col_name, Value::Null));
                            continue;
                        }
                    }
                }
                (
                    COL_ENCODING_RLE,
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                ) => {
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let num_runs = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut cumulative = 0usize;
                    let mut found = Value::Null;
                    for run_i in 0..num_runs {
                        let mut rb = [0u8; 12];
                        self.read_cached_bytes(data_base + 16 + (run_i * 12) as u64, &mut rb)?;
                        let run_val = i64::from_le_bytes(rb[0..8].try_into().unwrap());
                        let run_len = u32::from_le_bytes(rb[8..12].try_into().unwrap()) as usize;
                        cumulative += run_len;
                        if local_idx < cumulative {
                            found = Value::Int64(run_val);
                            break;
                        }
                    }
                    found
                }
                (COL_ENCODING_RLE_BOOL, ColumnType::Bool) => {
                    let mut hdr = [0u8; 16];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let num_runs = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                    if local_idx >= count {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut cumulative = 0usize;
                    let mut found = Value::Null;
                    for run_i in 0..num_runs {
                        let mut rb = [0u8; 5];
                        self.read_cached_bytes(data_base + 16 + (run_i * 5) as u64, &mut rb)?;
                        let run_val = rb[0] != 0;
                        let run_len = u32::from_le_bytes(rb[1..5].try_into().unwrap()) as usize;
                        cumulative += run_len;
                        if local_idx < cumulative {
                            found = Value::Bool(run_val);
                            break;
                        }
                    }
                    found
                }
                (
                    COL_ENCODING_PLAIN,
                    ColumnType::FixedList | ColumnType::Float16List,
                ) => {
                    // Same targeted read as the full point lane: header plus the
                    // one row's bytes, never the whole vector column.
                    let mut hdr = [0u8; 12];
                    self.read_cached_bytes(data_base, &mut hdr)?;
                    let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                    let dim = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                    let width = match col_type {
                        ColumnType::Float16List | ColumnType::BFloat16List => dim * 2,
                        _ => dim * 4,
                    };
                    if local_idx >= count || width == 0 {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let mut buf = vec![0u8; width];
                    self.read_cached_bytes(data_base + (12 + local_idx * width) as u64, &mut buf)?;
                    Value::FixedList(buf)
                }
                _ => return Ok(None),
            };
            result.push((col_name, val));
        }

        Ok(Some(result))
    }

    /// RCIX pread batch read: builds Arrow RecordBatch for first `rows_to_take` rows
    /// using page cache instead of mmap. Only reads the minimal bytes per column:
    ///   - PLAIN Int64/Float64: 8 + N*8 bytes  (not 8 + rg_rows*8)
    ///   - BITPACK:             17 + ceil(N*bw/8) bytes
    ///   - PLAIN String:        offsets(N+1*4) + string data for first N strings
    ///   - StringDict:          indices(N*4) + full dict (small for low-cardinality)
    pub(crate) fn to_arrow_batch_pread_rcix(
        &self,
        col_indices: &[usize],
        include_id: bool,
        rows_to_take: usize,
    ) -> io::Result<Option<arrow::record_batch::RecordBatch>> {
        use arrow::array::{BooleanArray, Float64Array, Int64Array, StringArray};
        use arrow::datatypes::{DataType as ArrowDataType, Field, Schema};
        use std::sync::Arc;

        let footer = match self.v4_footer.read().as_ref() {
            Some(f) => f.clone(),
            None => return Ok(None),
        };
        // Only safe for single-RG or multi-RG where limit fits within first RG.
        // (multi-RG full-scan via to_arrow_batch_with_limit must use mmap path)
        let rg_meta = match footer.row_groups.first() {
            Some(r) if r.row_count > 0 => r,
            _ => return Ok(None),
        };
        if rg_meta.deletion_count > 0 {
            return Ok(None);
        }
        if footer.col_offsets.is_empty() || footer.col_offsets[0].is_empty() {
            return Ok(None);
        }
        let rg_rows = rg_meta.row_count as usize;
        // For multi-RG: only use pread if limit fits within first RG; else mmap handles full scan
        if footer.row_groups.len() > 1 && rows_to_take > rg_rows {
            return Ok(None);
        }
        let n = rows_to_take.min(rg_rows);
        if n == 0 {
            return Ok(None);
        }
        let body_base = rg_meta.offset + 32;
        let null_bitmap_len = (rg_rows + 7) / 8;
        let col_offsets = &footer.col_offsets[0];
        let schema = &footer.schema;

        // Check RG header compression flag
        let mut rg_hdr = [0u8; 32];
        self.read_cached_bytes(rg_meta.offset, &mut rg_hdr)?;
        if rg_hdr[29] > RG_CHUNKED_ENCODING_VERSION {
            return Err(err_data(format!(
                "row group encoding version {} is newer than this build supports ({})",
                rg_hdr[29], RG_CHUNKED_ENCODING_VERSION
            )));
        }
        if rg_hdr[28] != RG_COMPRESS_NONE || rg_hdr[29] != RG_ENCODING_VERSION {
            return Ok(None);
        }

        let mut fields: Vec<arrow::datatypes::Field> = Vec::new();
        let mut arrays: Vec<arrow::array::ArrayRef> = Vec::new();

        if include_id {
            // A contiguous row group stores no ID section: rebuild the IDs from
            // `min_id`, exactly as `rg_id_at` does. Decoding column bytes as IDs
            // would read the deletion vector, null bitmap and encoding prefix.
            let ids: Vec<i64> = if rg_hdr[30] == RG_IDS_IMPLICIT_CONTIGUOUS {
                (0..n)
                    .map(|i| rg_meta.min_id.saturating_add(i as u64) as i64)
                    .collect()
            } else {
                let mut id_buf = vec![0u8; n * 8];
                self.read_cached_bytes(body_base, &mut id_buf)?;
                (0..n)
                    .map(|i| i64::from_le_bytes(id_buf[i * 8..i * 8 + 8].try_into().unwrap()))
                    .collect()
            };
            fields.push(Field::new("_id", ArrowDataType::Int64, false));
            arrays.push(Arc::new(Int64Array::from(ids)));
        }

        for &col_idx in col_indices {
            // Schema evolution: column added after this RG — fall back to mmap path
            if col_idx >= col_offsets.len() {
                return Ok(None);
            }
            let (col_name, col_type) = &schema.columns[col_idx];
            let col_abs = body_base + col_offsets[col_idx] as u64;

            // null bitmap: only read bytes needed for first n rows (not full null_bitmap_len)
            let needed_null_bytes = (n + 7) / 8;
            let mut null_bytes = vec![0u8; needed_null_bytes];
            self.read_cached_bytes(col_abs, &mut null_bytes)?;
            let null_flags: Vec<bool> = (0..n)
                .map(|i| (null_bytes[i / 8] >> (i % 8)) & 1 == 1)
                .collect();
            let has_nulls = null_flags.iter().any(|&b| b);

            // Read encoding byte + data payload in ONE call starting at data_start.
            // enc[0] = encoding, rest = payload. Saves one read_cached_bytes call per column.
            let data_start = col_abs + null_bitmap_len as u64;

            let arrow_dt;
            let arr: arrow::array::ArrayRef = {
                // Peek at encoding byte with a small read covering enc + header
                let mut enc_buf = [0u8; 1];
                self.read_cached_bytes(data_start, &mut enc_buf)?;
                let encoding = enc_buf[0];
                let payload = data_start + 1;
                match (encoding, col_type) {
                    (
                        0,
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => {
                        arrow_dt = ArrowDataType::Int64;
                        let mut buf = vec![0u8; 8 + n * 8];
                        self.read_cached_bytes(payload, &mut buf)?;
                        let vals: Vec<Option<i64>> = (0..n)
                            .map(|i| {
                                if null_flags[i] {
                                    None
                                } else {
                                    Some(i64::from_le_bytes(
                                        buf[8 + i * 8..8 + i * 8 + 8].try_into().unwrap(),
                                    ))
                                }
                            })
                            .collect();
                        Arc::new(Int64Array::from(vals))
                    }
                    (0, ColumnType::Float64 | ColumnType::Float32) => {
                        arrow_dt = ArrowDataType::Float64;
                        let mut buf = vec![0u8; 8 + n * 8];
                        self.read_cached_bytes(payload, &mut buf)?;
                        let vals: Vec<Option<f64>> = (0..n)
                            .map(|i| {
                                if null_flags[i] {
                                    None
                                } else {
                                    Some(f64::from_le_bytes(
                                        buf[8 + i * 8..8 + i * 8 + 8].try_into().unwrap(),
                                    ))
                                }
                            })
                            .collect();
                        Arc::new(Float64Array::from(vals))
                    }
                    (0, ColumnType::Bool) => {
                        arrow_dt = ArrowDataType::Boolean;
                        let byte_count = (n + 7) / 8;
                        let mut buf = vec![0u8; 8 + byte_count]; // skip count header
                        self.read_cached_bytes(payload, &mut buf)?;
                        let bools: Vec<Option<bool>> = (0..n)
                            .map(|i| {
                                if null_flags[i] {
                                    None
                                } else {
                                    Some((buf[8 + i / 8] >> (i % 8)) & 1 == 1)
                                }
                            })
                            .collect();
                        Arc::new(BooleanArray::from(bools))
                    }
                    (0, ColumnType::String) => {
                        arrow_dt = ArrowDataType::Utf8;
                        // Read count + first (n+1) offsets
                        let mut hdr = vec![0u8; 8 + (n + 1) * 4];
                        self.read_cached_bytes(payload, &mut hdr)?;
                        let all_off_end_u32 =
                            u32::from_le_bytes(hdr[8 + n * 4..8 + n * 4 + 4].try_into().unwrap())
                                as usize;
                        // data section starts at payload + 8 + (rg_rows+1)*4 + 8
                        // but we can compute it from next col or we read from col structure:
                        // offset 0..rg_rows+1 offsets, then data_len (8), then data
                        // For first n rows, string data is at [0..all_off_end_u32] in the data buffer
                        // data_buf_abs = payload + 8 + (rg_rows+1)*4 + 8
                        // We read just all_off_end_u32 bytes of string data
                        let data_buf_abs = payload + 8 + (rg_rows + 1) as u64 * 4 + 8;
                        let mut str_data = vec![0u8; all_off_end_u32];
                        if all_off_end_u32 > 0 {
                            self.read_cached_bytes(data_buf_abs, &mut str_data)?;
                        }
                        let vals: Vec<Option<&str>> = (0..n)
                            .map(|i| {
                                if null_flags[i] {
                                    return None;
                                }
                                let s = u32::from_le_bytes(
                                    hdr[8 + i * 4..8 + i * 4 + 4].try_into().unwrap(),
                                ) as usize;
                                let e = u32::from_le_bytes(
                                    hdr[8 + i * 4 + 4..8 + i * 4 + 8].try_into().unwrap(),
                                ) as usize;
                                if s <= e && e <= str_data.len() {
                                    std::str::from_utf8(&str_data[s..e]).ok()
                                } else {
                                    Some("")
                                }
                            })
                            .collect();
                        Arc::new(StringArray::from(vals))
                    }
                    (0, ColumnType::StringDict) => {
                        arrow_dt = ArrowDataType::Utf8;
                        let mut hdr = [0u8; 16];
                        self.read_cached_bytes(payload, &mut hdr)?;
                        let row_count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
                        let dict_size = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
                        let mut idx_buf = vec![0u8; n * 4];
                        self.read_cached_bytes(payload + 16, &mut idx_buf)?;
                        // dict section: after all row_count indices
                        let dict_abs = payload + 16 + row_count as u64 * 4;
                        let dict_off_bytes = dict_size * 4;
                        let mut dict_hdr = vec![0u8; dict_off_bytes + 8];
                        if dict_size > 0 {
                            self.read_cached_bytes(dict_abs, &mut dict_hdr)?;
                        }
                        let dict_data_len = if dict_hdr.len() >= dict_off_bytes + 8 {
                            u64::from_le_bytes(
                                dict_hdr[dict_off_bytes..dict_off_bytes + 8]
                                    .try_into()
                                    .unwrap(),
                            ) as usize
                        } else {
                            0
                        };
                        let mut dict_data = vec![0u8; dict_data_len];
                        if dict_data_len > 0 {
                            self.read_cached_bytes(
                                dict_abs + dict_off_bytes as u64 + 8,
                                &mut dict_data,
                            )?;
                        }
                        let vals: Vec<Option<&str>> = (0..n)
                            .map(|i| {
                                if null_flags[i] {
                                    return None;
                                }
                                let di_raw = u32::from_le_bytes(
                                    idx_buf[i * 4..i * 4 + 4].try_into().unwrap(),
                                ) as usize;
                                if di_raw == 0 || di_raw > dict_size {
                                    return Some("");
                                }
                                let di = di_raw - 1;
                                let off_off = di * 4;
                                if off_off + 8 > dict_hdr.len() {
                                    return Some("");
                                }
                                let s = u32::from_le_bytes(
                                    dict_hdr[off_off..off_off + 4].try_into().unwrap(),
                                ) as usize;
                                let e = u32::from_le_bytes(
                                    dict_hdr[off_off + 4..off_off + 8].try_into().unwrap(),
                                ) as usize;
                                if s <= e && e <= dict_data.len() {
                                    std::str::from_utf8(&dict_data[s..e]).ok()
                                } else {
                                    Some("")
                                }
                            })
                            .collect();
                        Arc::new(StringArray::from(vals))
                    }
                    (
                        2, /* BITPACK */
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => {
                        arrow_dt = ArrowDataType::Int64;
                        let mut bp_hdr = [0u8; 17];
                        self.read_cached_bytes(payload, &mut bp_hdr)?;
                        let bit_width = bp_hdr[8] as usize;
                        let min_val = i64::from_le_bytes(bp_hdr[9..17].try_into().unwrap());
                        let packed_bytes = if bit_width > 0 {
                            (n * bit_width + 7) / 8
                        } else {
                            0
                        };
                        let mut packed = vec![0u8; packed_bytes];
                        if packed_bytes > 0 {
                            self.read_cached_bytes(payload + 17, &mut packed)?;
                        }
                        let vals: Vec<Option<i64>> = (0..n)
                            .map(|i| {
                                if null_flags[i] || bit_width == 0 {
                                    return None;
                                }
                                let bit_pos = i * bit_width;
                                let byte_off = bit_pos / 8;
                                let bit_shift = bit_pos % 8;
                                // Full window: a three-byte read dropped the high
                                // bits of any value wider than ~17 bits.
                                let bytes_need = ((bit_shift + bit_width + 7) / 8).min(8);
                                let mut b = [0u8; 8];
                                for k in 0..bytes_need {
                                    if byte_off + k < packed.len() {
                                        b[k] = packed[byte_off + k];
                                    }
                                }
                                let raw = u64::from_le_bytes(b);
                                let mask = if bit_width >= 64 {
                                    u64::MAX
                                } else {
                                    (1u64 << bit_width) - 1
                                };
                                Some(min_val.wrapping_add(((raw >> bit_shift) & mask) as i64))
                            })
                            .collect();
                        Arc::new(Int64Array::from(vals))
                    }
                    (
                        1, /* RLE */
                        ColumnType::Int64
                        | ColumnType::Int8
                        | ColumnType::Int16
                        | ColumnType::Int32
                        | ColumnType::UInt8
                        | ColumnType::UInt16
                        | ColumnType::UInt32
                        | ColumnType::UInt64
                        | ColumnType::Timestamp
                        | ColumnType::Date,
                    ) => {
                        arrow_dt = ArrowDataType::Int64;
                        let mut rle_hdr = [0u8; 16];
                        self.read_cached_bytes(payload, &mut rle_hdr)?;
                        let num_runs =
                            u64::from_le_bytes(rle_hdr[8..16].try_into().unwrap()) as usize;
                        let mut run_buf = vec![0u8; num_runs * 12];
                        if num_runs > 0 {
                            self.read_cached_bytes(payload + 16, &mut run_buf)?;
                        }
                        // decode first n values
                        let mut vals: Vec<Option<i64>> = Vec::with_capacity(n);
                        let mut cum = 0usize;
                        let mut run_i = 0usize;
                        for row_i in 0..n {
                            if null_flags[row_i] {
                                vals.push(None);
                                continue;
                            }
                            while run_i < num_runs
                                && cum
                                    + u32::from_le_bytes(
                                        run_buf[run_i * 12 + 8..run_i * 12 + 12]
                                            .try_into()
                                            .unwrap(),
                                    ) as usize
                                    <= row_i
                            {
                                cum += u32::from_le_bytes(
                                    run_buf[run_i * 12 + 8..run_i * 12 + 12].try_into().unwrap(),
                                ) as usize;
                                run_i += 1;
                            }
                            let v = if run_i < num_runs {
                                i64::from_le_bytes(
                                    run_buf[run_i * 12..run_i * 12 + 8].try_into().unwrap(),
                                )
                            } else {
                                0
                            };
                            vals.push(Some(v));
                        }
                        Arc::new(Int64Array::from(vals))
                    }
                    _ => return Ok(None), // unknown encoding — caller falls to mmap path
                }
            };
            // D5: the fixed 8-byte payload of the time family is decoded as
            // `Int64` above; relabel it so LIMIT/point readers return
            // datetime/date/time/timedelta instead of raw integers.
            let (arrow_dt, arr) = if col_type.is_time_family() {
                match arr.as_any().downcast_ref::<Int64Array>() {
                    Some(values) => {
                        crate::storage::on_demand::time_family_arrow_from_i64(*col_type, values)
                    }
                    None => (arrow_dt, arr),
                }
            } else {
                (arrow_dt, arr)
            };
            fields.push(Field::new(col_name.as_str(), arrow_dt, has_nulls));
            arrays.push(arr);
        }

        let arrow_schema = Arc::new(Schema::new(fields));
        match arrow::record_batch::RecordBatch::try_new(arrow_schema, arrays) {
            Ok(batch) => Ok(Some(batch)),
            Err(_) => Ok(None),
        }
    }

    /// Ultra-fast point lookup: returns Vec<(col_name, Value)> directly from V4 columns
    /// Bypasses Arrow conversion and HashMap overhead
    /// Read one BITPACK int64 value from a page-cached row-group body.
    ///
    /// The bit window must cover `bit_shift + bit_width` bits. Reading a fixed
    /// three-byte window silently dropped the high bits of every value above
    /// ~17 bits of width (a 22-bit value at shift 6 needs 29 bits), which made
    /// `retrieve` return truncated values for wide ranges while scans were
    /// correct. The window is read in full and only clamped to the packed
    /// section, whose padding bits are zero.
    fn read_bitpack_i64_at(&self, data_base: u64, local_idx: usize) -> io::Result<Option<i64>> {
        let mut hdr = [0u8; 17];
        self.read_cached_bytes(data_base, &mut hdr)?;
        let count = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
        let bit_width = hdr[8] as usize;
        let min_val = i64::from_le_bytes(hdr[9..17].try_into().unwrap());
        if local_idx >= count {
            return Ok(None);
        }
        if bit_width == 0 {
            return Ok(Some(min_val));
        }
        if bit_width > 64 {
            return Err(err_data("BitPack Int64: invalid bit width"));
        }
        let bit_pos = local_idx * bit_width;
        let byte_off = bit_pos / 8;
        let bit_shift = bit_pos % 8;
        let packed_bytes = (count * bit_width + 7) / 8;
        let available = packed_bytes.saturating_sub(byte_off);
        if available == 0 {
            return Ok(None);
        }
        let take = ((bit_shift + bit_width + 7) / 8).min(8).min(available);
        let mut bits = [0u8; 8];
        self.read_cached_bytes(data_base + 17 + byte_off as u64, &mut bits[..take])?;
        let raw = u64::from_le_bytes(bits);
        let mask = if bit_width >= 64 {
            u64::MAX
        } else {
            (1u64 << bit_width) - 1
        };
        Ok(Some(min_val.wrapping_add(((raw >> bit_shift) & mask) as i64)))
    }

    fn read_in_memory_row_by_id_values(
        &self,
        id: u64,
    ) -> io::Result<Option<Vec<(String, crate::data::Value)>>> {
        use crate::data::Value;

        let ids_guard = self.ids.read();
        let row_idx = match ids_guard.binary_search(&id) {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        if self.is_deleted(row_idx) {
            return Ok(None);
        }
        drop(ids_guard);

        let schema = self.schema.read();
        let columns = self.columns.read();
        let nulls = self.nulls.read();

        let mut result = Vec::with_capacity(schema.column_count() + 1);
        result.push(("_id".to_string(), Value::Int64(id as i64)));

        for (col_idx, (col_name, _)) in schema.columns.iter().enumerate() {
            // Check null
            if col_idx < nulls.len() && !nulls[col_idx].is_empty() {
                let b = row_idx / 8;
                let bit = row_idx % 8;
                if b < nulls[col_idx].len() && (nulls[col_idx][b] >> bit) & 1 == 1 {
                    result.push((col_name.clone(), Value::Null));
                    continue;
                }
            }

            if col_idx >= columns.len() {
                result.push((col_name.clone(), Value::Null));
                continue;
            }

            let val = column_value_at(&columns[col_idx], row_idx);
            result.push((col_name.clone(), val));
        }

        Ok(Some(result))
    }

    pub fn read_row_by_id_values(
        &self,
        id: u64,
    ) -> io::Result<Option<Vec<(String, crate::data::Value)>>> {
        self.read_row_by_id_values_projected(id, None)
    }

    /// Point read that decodes only the columns the caller named (`None` = all).
    ///
    /// A compressed row group used to be read by walking every column in body
    /// order and decoding each one just to reach the requested row. The write
    /// path has always recorded the per-column directory (`col_offsets`) for
    /// those groups as well — it is filled before `compress_rg_body` is called —
    /// and the decompressed body is byte-identical to the uncompressed layout the
    /// directory addresses. This lane therefore uses the directory for compressed
    /// groups too, and never decodes a column the caller did not ask for.
    pub fn read_row_by_id_values_projected(
        &self,
        id: u64,
        columns: Option<&[&str]>,
    ) -> io::Result<Option<Vec<(String, crate::data::Value)>>> {

        use crate::data::Value;

        let is_v4 = self.is_v4_format();
        if !is_v4 {
            return Ok(None);
        }
        if let Some(row) = self.read_in_memory_row_by_id_values(id)? {
            return Ok(Some(row));
        }
        {
            // RCIX MMAP PATH: always try first, even if data is also in memory.
            // Avoids building the 1M-entry id_to_idx HashMap (~0.76ms).
            // DIRECT MMAP PATH: Find RG via min_id/max_id (no decompression needed).
            //
            // Only the fields a point read needs are taken from the footer:
            // `get_or_load_footer` hands back an owned copy of the whole footer
            // (row groups, zone maps, every group's column directory, schema
            // strings), and at a few dozen row groups that copy costs more than
            // the read it serves (measured ~27 us for 200k rows x 16 columns in 49
            // groups). `retrieve_rcix` has always extracted fields this way; the
            // decoding lane did not.
            if self.v4_footer.read().is_none() {
                let _ = self.get_or_load_footer()?;
            }
            let (rg_offset, rg_data_size, rg_rows, rg_min_id, col_offsets_rg, schema_columns) = {
                let fg = self.v4_footer.read();
                let Some(footer) = fg.as_ref() else {
                    return Ok(None);
                };
                let Some(rg_i) = find_row_group_for_id(&footer.row_groups, id) else {
                    return Ok(None);
                };
                let rg_meta = &footer.row_groups[rg_i];
                (
                    rg_meta.offset,
                    rg_meta.data_size,
                    rg_meta.row_count as usize,
                    rg_meta.min_id,
                    footer.col_offsets.get(rg_i).cloned().unwrap_or_default(),
                    footer.schema.columns.clone(),
                )
            };
            let col_count = schema_columns.len();
            // `_id` is always returned (the projected callers select from the
            // returned pairs), so a named projection only narrows the physical
            // columns decoded below.
            let selected: Vec<usize> = match columns {
                None => (0..col_count).collect(),
                Some(names) => names
                    .iter()
                    .filter(|name| **name != "_id")
                    .filter_map(|name| {
                        schema_columns
                            .iter()
                            .position(|(col_name, _)| col_name == name)
                    })
                    .collect(),
            };

            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open for point lookup"))?;
            let mut mmap_guard = self.mmap_cache.write();
            let mmap_ref = mmap_guard.get_or_create(file)?;

            // Step 1: Find RG via the id directory — O(log N_rgs), zero decompression.
            let rg_end = (rg_offset + rg_data_size) as usize;
            if rg_end > mmap_ref.len() {
                return Err(err_data("RG extends past EOF"));
            }
            let rg_bytes = &mmap_ref[rg_offset as usize..rg_end];
            if rg_bytes.len() < 32 {
                return Ok(None);
            }
            let compress_flag = rg_bytes[28];
            let encoding_version = rg_bytes[29];
            let id_encoding = rg_bytes[30];
            let id_section_len = rg_id_section_len(rg_rows, id_encoding);

            // Step 2: RCIX fast path — enc_ver ≥ 1 and a column directory present.
            // The directory addresses the *logical* body layout, so it serves a
            // compressed group too once that group's body has been decompressed
            // (which is cached across point reads).
            let has_rcix = rg_columns_are_encoded(encoding_version)
                && col_offsets_rg.len() >= col_count;

            if has_rcix {
                let cached_body = if compress_flag == RG_COMPRESS_NONE {
                    None
                } else {
                    self.decompressed_rg_body(
                        rg_offset,
                        rg_offset + rg_data_size,
                        compress_flag,
                        rg_bytes.get(32..).unwrap_or(&[]),
                    )?
                };
                let body: &[u8] = cached_body
                    .as_ref()
                    .map_or(rg_bytes.get(32..).unwrap_or(&[]), |buf| buf.as_slice());

                // Step 3: O(1) local_idx — try direct id-based index, verify, else binary search.
                let guess = (id.saturating_sub(rg_min_id)) as usize;
                let local_idx = if guess < rg_rows {
                    if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                        guess
                    } else {
                        let Some(id_at) =
                            rg_id_at(body, rg_rows, rg_min_id, id_encoding, guess)
                        else {
                            return Ok(None);
                        };
                        if id_at == id {
                            guess
                        } else {
                            let ids_cow = bytes_as_u64_slice(&body[..id_section_len], rg_rows);
                            match ids_cow.binary_search(&id) {
                                Ok(i) => i,
                                Err(_) => return Ok(None),
                            }
                        }
                    }
                } else {
                    if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                        return Ok(None);
                    }
                    let ids_cow = bytes_as_u64_slice(&body[..id_section_len], rg_rows);
                    match ids_cow.binary_search(&id) {
                        Ok(i) => i,
                        Err(_) => return Ok(None),
                    }
                };

                // Step 4: Check deletion bit.
                let del_start = id_section_len;
                if del_start + local_idx / 8 >= body.len() {
                    return Ok(None);
                }
                if (body[del_start + local_idx / 8] >> (local_idx % 8)) & 1 == 1 {
                    return Ok(None);
                }

                let null_bitmap_len = (rg_rows + 7) / 8;
                #[cfg(test)]
                if compress_flag != RG_COMPRESS_NONE {
                    COMPRESSED_DIRECTORY_POINT_READS.with(|count| count.set(count.get() + 1));
                }
                let col_offsets = &col_offsets_rg;
                let schema = &schema_columns;
                let mut result = Vec::with_capacity(selected.len() + 1);
                result.push(("_id".to_string(), Value::Int64(id as i64)));

                // Step 5: RCIX jump to each requested column — O(1) per column,
                // no sequential scan, and no decode of an unrequested column.
                for &col_idx in &selected {
                    let col_name = schema[col_idx].0.clone();
                    let col_type = schema[col_idx].1;
                    let col_start = col_offsets[col_idx] as usize;

                    if col_start + null_bitmap_len > body.len() {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let is_null = (body[col_start + local_idx / 8] >> (local_idx % 8)) & 1 == 1;
                    let data_start = col_start + null_bitmap_len;
                    if is_null || data_start >= body.len() {
                        result.push((col_name, Value::Null));
                        continue;
                    }
                    let col_bytes = &body[data_start..];

                    let val = decode_point_column_value(
                        col_bytes,
                        col_type,
                        encoding_version,
                        local_idx,
                        &|bytes| self.read_blob_value(bytes),
                    )?;

                    result.push((col_name, val));
                }

                drop(mmap_guard);
                drop(file_guard);
                return Ok(Some(result));
            }

            // Fallback: compressed RG or no RCIX — decompress (cached across point
            // reads), binary search, sequential scan.
            let cached_body = self.decompressed_rg_body(
                rg_offset,
                rg_offset + rg_data_size,
                compress_flag,
                rg_bytes.get(32..).unwrap_or(&[]),
            )?;
            let body: &[u8] = cached_body.as_deref().map_or(rg_bytes.get(32..).unwrap_or(&[]), |body| body.as_slice());
            if id_section_len > body.len() {
                return Ok(None);
            }
            let local_idx = if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                let offset = id.saturating_sub(rg_min_id) as usize;
                if offset >= rg_rows {
                    return Ok(None);
                }
                offset
            } else {
                let ids_cow = bytes_as_u64_slice(&body[..id_section_len], rg_rows);
                match ids_cow.binary_search(&id) {
                    Ok(i) => i,
                    Err(_) => return Ok(None),
                }
            };
            let del_start = id_section_len;
            let del_vec_len = (rg_rows + 7) / 8;
            if del_start + del_vec_len > body.len() {
                return Ok(None);
            }
            if (body[del_start + local_idx / 8] >> (local_idx % 8)) & 1 == 1 {
                return Ok(None);
            }
            let mut pos = del_start + del_vec_len;
            let null_bitmap_len = (rg_rows + 7) / 8;
            let schema = &schema_columns;
            let mut result = Vec::with_capacity(selected.len() + 1);
            result.push(("_id".to_string(), Value::Int64(id as i64)));
            let mut wanted = vec![false; col_count];
            for &col_idx in &selected {
                if col_idx < col_count {
                    wanted[col_idx] = true;
                }
            }
            for col_idx in 0..col_count {
                if pos + null_bitmap_len > body.len() {
                    break;
                }
                let null_bytes = &body[pos..pos + null_bitmap_len];
                pos += null_bitmap_len;
                let is_null = (null_bytes[local_idx / 8] >> (local_idx % 8)) & 1 == 1;
                let col_type = schema[col_idx].1;
                let col_name = schema[col_idx].0.clone();
                let col_bytes = &body[pos..];
                let consumed = if rg_columns_are_encoded(encoding_version) {
                    skip_column_encoded(col_bytes, col_type)?
                } else {
                    ColumnData::skip_bytes_typed(col_bytes, col_type)?
                };
                // The body is walked in column order because that is how the
                // bytes are laid out; a column the caller did not request still
                // needs no decode at all.
                if !wanted[col_idx] {
                    pos += consumed;
                    continue;
                }
                if is_null {
                    pos += consumed;
                    result.push((col_name, Value::Null));
                    continue;
                }
                let val = decode_point_column_value(
                    col_bytes,
                    col_type,
                    encoding_version,
                    local_idx,
                    &|bytes| self.read_blob_value(bytes),
                )?;
                pos += consumed;
                result.push((col_name, val));
            }
            drop(mmap_guard);
            drop(file_guard);
            return Ok(Some(result));
        }
    }

    /// Fast SELECT * LIMIT N: read first N non-deleted rows directly from V4 columns
    /// Returns (column_names, rows) where each row is Vec<Value>
    /// Bypasses SQL parsing and Arrow conversion entirely
    pub fn read_rows_limit_values(
        &self,
        limit: usize,
    ) -> io::Result<Option<(Vec<String>, Vec<Vec<crate::data::Value>>)>> {

        use crate::data::Value;

        let is_v4 = self.is_v4_format();
        if !is_v4 {
            return Ok(None);
        }

        // MMAP PATH: scan from disk if no in-memory data
        if !self.has_v4_in_memory_data() {
            return self.read_rows_limit_values_mmap(limit);
        }

        let schema = self.schema.read();
        let columns = self.columns.read();
        let nulls = self.nulls.read();
        let ids = self.ids.read();
        let deleted = self.deleted.read();
        let total_rows = ids.len();
        let has_deleted = deleted.iter().any(|&b| b != 0);

        // Build column names
        let mut col_names = Vec::with_capacity(schema.column_count() + 1);
        col_names.push("_id".to_string());
        for (name, _) in &schema.columns {
            col_names.push(name.clone());
        }

        let actual_limit = limit.min(total_rows);
        let mut rows: Vec<Vec<Value>> = Vec::with_capacity(actual_limit);
        let mut emitted = 0usize;

        for row_idx in 0..total_rows {
            if emitted >= limit {
                break;
            }
            // Skip deleted
            if has_deleted {
                let b = row_idx / 8;
                let bit = row_idx % 8;
                if b < deleted.len() && (deleted[b] >> bit) & 1 != 0 {
                    continue;
                }
            }

            let mut row = Vec::with_capacity(col_names.len());
            // _id
            row.push(if row_idx < ids.len() {
                Value::Int64(ids[row_idx] as i64)
            } else {
                Value::Null
            });

            for col_idx in 0..schema.column_count() {
                // Null check
                if col_idx < nulls.len() && !nulls[col_idx].is_empty() {
                    let b = row_idx / 8;
                    let bit = row_idx % 8;
                    if b < nulls[col_idx].len() && (nulls[col_idx][b] >> bit) & 1 == 1 {
                        row.push(Value::Null);
                        continue;
                    }
                }
                if col_idx >= columns.len() {
                    row.push(Value::Null);
                    continue;
                }

                let val = match &columns[col_idx] {
                    ColumnData::Int64(v) => {
                        if row_idx < v.len() {
                            Value::Int64(v[row_idx])
                        } else {
                            Value::Null
                        }
                    }
                    ColumnData::Float64(v) => {
                        if row_idx < v.len() {
                            Value::Float64(v[row_idx])
                        } else {
                            Value::Null
                        }
                    }
                    ColumnData::String { offsets, data } => {
                        let count = offsets.len().saturating_sub(1);
                        if row_idx < count {
                            let s = offsets[row_idx] as usize;
                            let e = offsets[row_idx + 1] as usize;
                            Value::String(
                                std::str::from_utf8(&data[s..e]).unwrap_or("").to_string(),
                            )
                        } else {
                            Value::Null
                        }
                    }
                    ColumnData::Bool { data, len } => {
                        if row_idx < *len {
                            let b = row_idx / 8;
                            let bit = row_idx % 8;
                            if b < data.len() {
                                Value::Bool((data[b] >> bit) & 1 == 1)
                            } else {
                                Value::Null
                            }
                        } else {
                            Value::Null
                        }
                    }
                    ColumnData::Binary { offsets, data } => {
                        let count = offsets.len().saturating_sub(1);
                        if row_idx < count {
                            let s = offsets[row_idx] as usize;
                            let e = offsets[row_idx + 1] as usize;
                            Value::Binary(data[s..e].to_vec())
                        } else {
                            Value::Null
                        }
                    }
                    ColumnData::StringDict {
                        indices,
                        dict_offsets,
                        dict_data,
                    } => {
                        if row_idx < indices.len() {
                            let idx = indices[row_idx];
                            if idx == 0 {
                                Value::Null
                            } else {
                                let di = (idx - 1) as usize;
                                if di + 1 < dict_offsets.len() {
                                    let s = dict_offsets[di] as usize;
                                    let e = dict_offsets[di + 1] as usize;
                                    Value::String(
                                        std::str::from_utf8(&dict_data[s..e])
                                            .unwrap_or("")
                                            .to_string(),
                                    )
                                } else {
                                    Value::Null
                                }
                            }
                        } else {
                            Value::Null
                        }
                    }
                    _ => Value::Null,
                };
                row.push(val);
            }
            rows.push(row);
            emitted += 1;
        }

        Ok(Some((col_names, rows)))
    }

    /// MMAP PATH: Fast SELECT * LIMIT N
    fn read_rows_limit_values_mmap(
        &self,
        _limit: usize,
    ) -> io::Result<Option<(Vec<String>, Vec<Vec<crate::data::Value>>)>> {
        Ok(None)
    }

    /// OPTIMIZED: Read multiple rows by IDs using O(1) index lookups
    /// Returns Vec of (id, row_data) for found rows
    pub fn read_rows_by_ids(
        &self,
        ids: &[u64],
        column_names: Option<&[&str]>,
    ) -> io::Result<Vec<(u64, HashMap<String, ColumnData>)>> {

        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let is_v4 = self.is_v4_format();
        if is_v4 && !self.has_v4_in_memory_data() {
            // MMAP PATH: delegate to read_row_by_id per ID
            let mut results = Vec::with_capacity(ids.len());
            for &id in ids {
                if let Some(row) = self.read_row_by_id(id, column_names)? {
                    results.push((id, row));
                }
            }
            return Ok(results);
        }

        // Build id_to_idx if needed
        self.ensure_id_index();
        let id_to_idx = self.id_to_idx.read();
        let map = id_to_idx.as_ref().unwrap();

        // Collect valid row indices
        let mut valid_ids_indices: Vec<(u64, usize)> = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(&row_idx) = map.get(&id) {
                if !self.is_deleted(row_idx) {
                    valid_ids_indices.push((id, row_idx));
                }
            }
        }

        if valid_ids_indices.is_empty() {
            return Ok(Vec::new());
        }

        let indices: Vec<usize> = valid_ids_indices.iter().map(|(_, idx)| *idx).collect();
        drop(id_to_idx);

        // Read columns
        let schema = self.schema.read();

        let cols_to_read: Vec<(usize, String, ColumnType)> = if let Some(names) = column_names {
            names
                .iter()
                .filter_map(|&name| {
                    if name == "_id" {
                        None
                    } else {
                        schema
                            .get_index(name)
                            .map(|idx| (idx, name.to_string(), schema.columns[idx].1))
                    }
                })
                .collect()
        } else {
            schema
                .columns
                .iter()
                .enumerate()
                .map(|(idx, (name, dtype))| (idx, name.clone(), *dtype))
                .collect()
        };

        let total_rows = self.header.read().row_count as usize;
        drop(schema);

        // Read all columns for all indices
        let mut column_data: HashMap<String, ColumnData> = HashMap::new();
        let include_id = column_names
            .map(|cols| cols.contains(&"_id"))
            .unwrap_or(true);

        for (col_idx, col_name, col_type) in cols_to_read {
            let col_data =
                self.read_column_scattered_auto(col_idx, col_type, &indices, total_rows, is_v4)?;
            column_data.insert(col_name, col_data);
        }

        // Split into per-row results
        let mut results = Vec::with_capacity(valid_ids_indices.len());
        for (i, (id, _)) in valid_ids_indices.iter().enumerate() {
            let mut row_data = HashMap::new();
            if include_id {
                row_data.insert("_id".to_string(), ColumnData::Int64(vec![*id as i64]));
            }
            for (col_name, col_data) in &column_data {
                let single_val = col_data.filter_by_indices(&[i]);
                row_data.insert(col_name.clone(), single_val);
            }
            results.push((*id, row_data));
        }

        Ok(results)
    }

    /// Get the count of non-deleted rows (includes delta rows)
    pub fn active_row_count(&self) -> u64 {
        let base_active = self.active_count.load(std::sync::atomic::Ordering::Relaxed);
        let delta_rows = self.delta_row_count() as u64;
        let pending_delta_deletes = self.delta_store.read().delete_count() as u64;
        (base_active + delta_rows).saturating_sub(pending_delta_deletes)
    }

    /// Drop a column from schema (logical delete - data stays but column is removed from schema)
    /// When save() is called, only columns in schema will be written to file
    pub fn drop_column(&self, name: &str) -> io::Result<()> {
        let mut schema = self.schema.write();

        let dependents = schema.vector_dependents(name);
        if !dependents.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Cannot drop source vector column '{}'; quantized columns depend on it: {}",
                    name,
                    dependents.join(", ")
                ),
            ));
        }

        // Find column index
        let idx = match schema.get_index(name) {
            Some(idx) => idx,
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Column '{}' not found", name),
                ))
            }
        };

        // Remove from schema (logical delete)
        schema.columns.remove(idx);
        schema.name_to_idx.remove(name);
        schema.remove_vector_derivation(name);
        if idx < schema.constraints.len() {
            schema.constraints.remove(idx);
        }

        // Rebuild name_to_idx with updated indices
        // Collect names first to avoid borrow conflict
        let names: Vec<String> = schema.columns.iter().map(|(n, _)| n.clone()).collect();
        schema.name_to_idx.clear();
        for (i, n) in names.into_iter().enumerate() {
            schema.name_to_idx.insert(n, i);
        }

        // Also remove from in-memory structures to keep them in sync with schema
        // This ensures save() writes correct data
        {
            let mut columns = self.columns.write();
            let mut nulls = self.nulls.write();
            let mut column_index = self.column_index.write();

            if idx < columns.len() {
                columns.remove(idx);
            }
            if idx < nulls.len() {
                nulls.remove(idx);
            }
            if idx < column_index.len() {
                column_index.remove(idx);
            }
        }

        // Update header column count
        {
            let mut header = self.header.write();
            header.column_count = schema.column_count() as u32;
        }

        Ok(())
    }

    /// Add a new column to schema and storage with padding for existing rows
    pub fn add_column_with_padding(
        &self,
        name: &str,
        dtype: crate::data::DataType,
    ) -> io::Result<()> {
        let is_v4 = {
            let header = self.header.read();
            supported_file_version(header.version) && header.footer_offset > 0
        };
        let base_loaded = self.v4_base_loaded.load(Ordering::SeqCst);

        // V4 mmap-only: schema-only DDL. The footer schema is updated on the
        // next save() (update_v4_footer_schema) and read paths synthesize
        // all-NULL values for rows already on disk — no full load, no padding.
        if is_v4 && !base_loaded {
            let col_type = ColumnType::from_data_type(dtype)?;
            let mut schema = self.schema.write();
            schema.add_column(name, col_type);
            let mut header = self.header.write();
            header.column_count = schema.column_count() as u32;
            return Ok(());
        }

        // Loaded-base / legacy path: materialize and pad in memory.
        if !self.in_memory {
            self.load_all_columns_into_memory()?;
        }

        let col_type = ColumnType::from_data_type(dtype)?;

        let mut schema = self.schema.write();
        let mut columns = self.columns.write();
        let mut nulls = self.nulls.write();
        // Use header.row_count for V4 (IDs may not be loaded in mmap-only mode)
        let existing_row_count = {
            let header = self.header.read();
            let from_header = header.row_count as usize;
            drop(header);
            let ids = self.ids.read();
            let from_ids = ids.len();
            drop(ids);
            from_header.max(from_ids)
        };

        // Add to schema
        let idx = schema.add_column(name, col_type);

        // Ensure columns vector is large enough
        while columns.len() <= idx {
            let mut col = ColumnData::new(col_type);
            // Pad with defaults for existing rows
            match &mut col {
                ColumnData::Int64(v) => v.resize(existing_row_count, 0),
                ColumnData::Float64(v) => v.resize(existing_row_count, 0.0),
                ColumnData::String { offsets, .. } => {
                    for _ in 0..existing_row_count {
                        offsets.push(0);
                    }
                }
                ColumnData::Binary { offsets, .. } => {
                    for _ in 0..existing_row_count {
                        offsets.push(0);
                    }
                }
                ColumnData::Bool { len, .. } => {
                    *len = existing_row_count;
                }
                ColumnData::StringDict { indices, .. } => {
                    indices.resize(existing_row_count, 0);
                }
                ColumnData::FixedList { .. } => {}
                ColumnData::Float16List { .. } => {}
                ColumnData::QuantizedList { .. } => {}
            }
            columns.push(col);
            // SQL schema evolution has no implicit zero/empty default. Keep the
            // physical padding cheap, but mark every pre-existing row NULL.
            let mut null_bitmap = vec![0xFF; (existing_row_count + 7) / 8];
            if existing_row_count % 8 != 0 {
                let valid_bits = existing_row_count % 8;
                if let Some(last) = null_bitmap.last_mut() {
                    *last = (1u8 << valid_bits) - 1;
                }
            }
            nulls.push(null_bitmap);
        }

        // Update header
        {
            let mut header = self.header.write();
            header.column_count = schema.column_count() as u32;
        }

        Ok(())
    }

    /// Replace a row by ID (delete old row, insert new with SAME ID)
    /// Returns true if successful
    pub fn replace(&self, id: u64, data: &HashMap<String, ColumnValue>) -> io::Result<bool> {
        // Replacement reuses an existing ID and therefore cannot be represented as
        // an independent append row group: leaving the old and replacement copies
        // in separate groups makes point lookup order determine which value wins.
        // Materialize V4 data first so save() performs one coherent rewrite.
        if self.is_v4_format()
            && self.persisted_row_count.load(Ordering::SeqCst) > 0
            && !self.v4_base_loaded.load(Ordering::SeqCst)
        {
            self.load_all_columns_into_memory()?;
        }

        // Check if ID exists
        if !self.exists(id) {
            return Ok(false);
        }

        // Delete the old row (soft delete)
        self.delete(id);

        // Convert data to typed columns for insert_typed
        let mut int_columns: HashMap<String, Vec<i64>> = HashMap::new();
        let mut float_columns: HashMap<String, Vec<f64>> = HashMap::new();
        let mut string_columns: HashMap<String, Vec<String>> = HashMap::new();
        let mut binary_columns: HashMap<String, Vec<Vec<u8>>> = HashMap::new();
        let mut fixedlist_columns: HashMap<String, Vec<Vec<u8>>> = HashMap::new();
        let mut blob_columns: HashMap<String, Vec<Vec<u8>>> = HashMap::new();
        let mut bool_columns: HashMap<String, Vec<bool>> = HashMap::new();

        for (name, val) in data {
            match val {
                ColumnValue::Int64(v) => {
                    int_columns.insert(name.clone(), vec![*v]);
                }
                ColumnValue::Float64(v) => {
                    float_columns.insert(name.clone(), vec![*v]);
                }
                ColumnValue::String(v) => {
                    string_columns.insert(name.clone(), vec![v.clone()]);
                }
                ColumnValue::Binary(v) => {
                    binary_columns.insert(name.clone(), vec![v.clone()]);
                }
                ColumnValue::Blob(v) => {
                    blob_columns.insert(name.clone(), vec![self.write_blob_value(v)?]);
                }
                ColumnValue::FixedList(v) => {
                    fixedlist_columns.insert(name.clone(), vec![v.clone()]);
                }
                ColumnValue::Bool(v) => {
                    bool_columns.insert(name.clone(), vec![*v]);
                }
                ColumnValue::Null => {}
            }
        }

        // Use insert_typed but override the ID
        // Instead of using next_id, we'll use the original ID
        let ids = vec![id];

        // Ensure schema has all columns and pad new columns with defaults
        {
            let mut schema = self.schema.write();
            let mut columns = self.columns.write();
            let mut nulls = self.nulls.write();
            let ids = self.ids.read();
            let existing_row_count = ids.len();
            drop(ids);

            for name in sorted_keys(&int_columns) {
                let idx = schema.add_column(name, ColumnType::Int64);
                while columns.len() <= idx {
                    // New column - pad with defaults for existing rows
                    let mut col = ColumnData::new(ColumnType::Int64);
                    if let ColumnData::Int64(v) = &mut col {
                        v.resize(existing_row_count, 0);
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&float_columns) {
                let idx = schema.add_column(name, ColumnType::Float64);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Float64);
                    if let ColumnData::Float64(v) = &mut col {
                        v.resize(existing_row_count, 0.0);
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&string_columns) {
                let idx = schema.add_column(name, ColumnType::String);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::String);
                    if let ColumnData::String { offsets, .. } = &mut col {
                        // For strings, push empty string offsets for existing rows
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&binary_columns) {
                let idx = schema.add_column(name, ColumnType::Binary);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Binary);
                    if let ColumnData::Binary { offsets, .. } = &mut col {
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&fixedlist_columns) {
                let idx = schema.add_column(name, ColumnType::FixedList);
                let actual_type = schema.columns[idx].1;
                while columns.len() <= idx {
                    columns.push(ColumnData::new(actual_type));
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&blob_columns) {
                let idx = schema.add_column(name, ColumnType::Blob);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Blob);
                    if let ColumnData::Binary { offsets, .. } = &mut col {
                        for _ in 0..existing_row_count {
                            offsets.push(0);
                        }
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
            for name in sorted_keys(&bool_columns) {
                let idx = schema.add_column(name, ColumnType::Bool);
                while columns.len() <= idx {
                    let mut col = ColumnData::new(ColumnType::Bool);
                    if let ColumnData::Bool { len, .. } = &mut col {
                        *len = existing_row_count;
                    }
                    columns.push(col);
                    // The padded rows have no value for this column: mark them NULL.
                    nulls.push(missing_rows_null_bitmap(existing_row_count));
                }
            }
        }

        // Fixed-size vector columns have one established dimension for the
        // whole table: the physical layout is a fixed stride, so appending a
        // row with a different dimension would misalign every following row.
        // Validate the whole batch up front, before any column is mutated.
        for (name, values) in &fixedlist_columns {
            let Some(expected) = self.established_vector_dim(name)? else {
                continue;
            };
            for (row, value) in values.iter().enumerate() {
                if value.is_empty() {
                    // An omitted column arrives as an empty row (SQL INSERT
                    // that does not mention it); it appends no bytes and is
                    // not a dimension mismatch.
                    continue;
                }
                let got = value.len() / 4;
                if got != expected as usize {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "column '{name}' stores {expected}-dimension vectors; row {row} has {got}"
                        ),
                    ));
                }
            }
        }

        // Append ID
        self.ids.write().extend_from_slice(&ids);

        // Append column data
        {
            let schema = self.schema.read();
            let mut columns = self.columns.write();

            for (name, values) in int_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_i64(&values);
                }
            }
            for (name, values) in float_columns {
                if let Some(idx) = schema.get_index(&name) {
                    columns[idx].extend_f64(&values);
                }
            }
            for (name, values) in string_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        columns[idx].push_string(v);
                    }
                }
            }
            for (name, values) in binary_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        columns[idx].push_bytes(v);
                    }
                }
            }
            for (name, values) in fixedlist_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for value in &values {
                        match &mut columns[idx] {
                            ColumnData::FixedList { .. } => columns[idx].push_fixed_list(value),
                            ColumnData::Float16List { .. } => {
                                columns[idx].push_float16_list_from_f32(value)
                            }
                            ColumnData::QuantizedList { .. } => {
                                columns[idx].push_quantized_list_from_f32(value)?
                            }
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    format!("column '{}' is not a vector column", name),
                                ))
                            }
                        }
                    }
                }
            }
            for (name, values) in blob_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in &values {
                        columns[idx].push_bytes(v);
                    }
                }
            }
            for (name, values) in bool_columns {
                if let Some(idx) = schema.get_index(&name) {
                    for v in values {
                        columns[idx].push_bool(v);
                    }
                }
            }

            // Pad any schema columns not in the replacement data with defaults + null
            let expected_len = self.ids.read().len();
            let mut nulls = self.nulls.write();
            for col_idx in 0..schema.column_count() {
                if col_idx < columns.len() && columns[col_idx].len() < expected_len {
                    // This column wasn't in the replacement — pad with default
                    let deficit = expected_len - columns[col_idx].len();
                    for _ in 0..deficit {
                        match &mut columns[col_idx] {
                            ColumnData::Int64(v) => v.push(0),
                            ColumnData::Float64(v) => v.push(0.0),
                            ColumnData::String { offsets, .. } => {
                                offsets.push(*offsets.last().unwrap_or(&0));
                            }
                            ColumnData::Binary { offsets, .. } => {
                                offsets.push(*offsets.last().unwrap_or(&0));
                            }
                            ColumnData::Bool { data, len } => {
                                let byte_idx = *len / 8;
                                if byte_idx >= data.len() {
                                    data.push(0);
                                }
                                *len += 1;
                            }
                            ColumnData::StringDict { indices, .. } => indices.push(0),
                            ColumnData::FixedList { .. } => {} // pads implicitly
                            ColumnData::Float16List { .. } => {} // pads implicitly
                            ColumnData::QuantizedList { .. } => {} // pads implicitly
                        }
                    }
                    // Mark padded rows as null
                    if col_idx >= nulls.len() {
                        nulls.resize(col_idx + 1, Vec::new());
                    }
                    let total_rows = expected_len;
                    let null_len = (total_rows + 7) / 8;
                    nulls[col_idx].resize(null_len, 0);
                    for row in (total_rows - deficit)..total_rows {
                        nulls[col_idx][row / 8] |= 1 << (row % 8);
                    }
                }
            }
        }

        // Update header
        {
            let mut header = self.header.write();
            header.row_count = self.ids.read().len() as u64;
            header.column_count = self.schema.read().column_count() as u32;
        }

        // Update id_to_idx mapping only if it's already built
        {
            let ids_guard = self.ids.read();
            let mut id_to_idx = self.id_to_idx.write();
            if let Some(map) = id_to_idx.as_mut() {
                let row_idx = ids_guard.len() - 1;
                map.insert(id, row_idx);
            }
        }

        // Extend deleted bitmap
        {
            let mut deleted = self.deleted.write();
            let new_len = (self.ids.read().len() + 7) / 8;
            deleted.resize(new_len, 0);
        }

        // delete() decremented the active count; the replacement restores it.
        self.active_count.fetch_add(1, Ordering::Relaxed);
        // Mark the appended replacement so save() cannot take the deletion-only path.
        self.pending_rows.fetch_add(1, Ordering::Relaxed);

        Ok(true)
    }

    // ========================================================================
    // Persistence
    // ========================================================================

    /// Build a string dictionary only when its real serialized payload is at
    /// least 10% smaller. Exact sizing avoids periodic samples aliasing with
    /// repeated values and misclassifying medium-cardinality columns.
    fn dict_encode_if_smaller(col: &ColumnData) -> Option<ColumnData> {
        let row_count = match col {
            ColumnData::String { offsets, .. } => offsets.len().saturating_sub(1),
            _ => return None,
        };
        if row_count < 1000 {
            return None;
        }

        let encoded = col.to_dict_encoded()?;
        let plain_bytes = col.estimate_memory_bytes();
        let encoded_bytes = encoded.estimate_memory_bytes().saturating_add(8);
        (encoded_bytes < plain_bytes.saturating_mul(9) / 10).then_some(encoded)
    }

    /// Save to file (full rewrite with V4 format)
    ///
    /// MEMORY OPTIMIZED: Processes one column at a time using placeholder + seek-back.
    /// Peak memory = original columns (already in memory) + 1 filtered column copy,
    /// instead of original columns + ALL filtered column copies.
    ///
    /// Automatically converts low-cardinality string columns to dictionary encoding.
    pub fn save(&self) -> io::Result<()> {
        if self.in_memory {
            self.pending_rows.store(0, Ordering::SeqCst);
            return Ok(());
        }
        // OPTIMIZATION: For existing V4 files with only deletions (no new rows,
        // no schema changes), update deletion vectors in-place instead of full rewrite.
        // All other cases use the proven save_v4() full-rewrite path.
        // Note: append optimization is handled at engine level (write_typed→append_row_group).
        let header = self.header.read();
        let is_v4 = supported_file_version(header.version) && header.footer_offset > 0;
        drop(header);

        if is_v4 {
            let on_disk_rows = self.persisted_row_count.load(Ordering::SeqCst) as usize;
            let pending_rows = self.pending_rows.load(Ordering::SeqCst) as usize;
            let has_new_rows = pending_rows > 0;
            let base_loaded = self.v4_base_loaded.load(Ordering::SeqCst);
            let has_unloaded_base = on_disk_rows > 0 && has_new_rows && !base_loaded;

            // If base data isn't loaded but we have new rows, append the
            // already-buffered rows incrementally. Do not call append_row_group()
            // here: that API is for rows that are not yet in memory and will
            // extend ids/active_count after writing. These rows are the memtable
            // buffer itself, so extending again duplicates them on every flush.
            if has_unloaded_base {
                let ids = self.ids.read();
                let pending_start = ids.len().saturating_sub(pending_rows);
                let new_ids: Vec<u64> = ids[pending_start..].to_vec();
                drop(ids);
                let cols = self.columns.read();
                let new_cols: Vec<ColumnData> = cols.clone();
                drop(cols);
                let nulls = self.nulls.read();
                let new_nulls: Vec<Vec<u8>> = nulls.clone();
                drop(nulls);
                self.pending_rows.store(0, Ordering::SeqCst);
                self.write_row_group_to_disk(
                    &new_ids,
                    &new_cols,
                    &new_nulls,
                    Some(pending_start),
                )?;

                // Keep a warm insert backend as metadata-only after persistence.
                // Future single-row appends can reuse the schema/next_id/footer
                // without treating the already-persisted rows as pending again.
                self.ids.write().clear();
                self.columns.write().clear();
                self.nulls.write().clear();
                self.deleted.write().clear();
                *self.id_to_idx.write() = None;
                if self.has_pending_deltas() {
                    self.save_delta_store()?;
                }
                return Ok(());
            }

            if !has_new_rows
                && !base_loaded
                && (on_disk_rows > 0 || self.ids.read().is_empty())
            {
                // Schema-only change (add/drop/rename column) on V4 mmap-only.
                // Base data is NOT in memory — must NOT call save_v4() which
                // would rewrite with empty data and lose everything. Empty
                // tables (no on-disk rows and no in-memory rows) are also
                // schema-only: the only change is the footer schema.
                // Instead, update just the footer schema on disk.
                if self.has_pending_deltas() {
                    self.save_delta_store()?;
                }
                return self.update_v4_footer_schema();
            }

            if !has_new_rows {
                let deleted = self.deleted.read();
                let has_deletes = deleted.iter().any(|&b| b != 0);
                if has_deletes {
                    // Count deleted rows for compaction threshold
                    let del_count = (0..on_disk_rows)
                        .filter(|&i| {
                            let byte_idx = i / 8;
                            let bit_idx = i % 8;
                            byte_idx < deleted.len() && (deleted[byte_idx] >> bit_idx) & 1 == 1
                        })
                        .count();
                    drop(deleted);
                    let ratio = if on_disk_rows > 0 {
                        del_count as f64 / on_disk_rows as f64
                    } else {
                        0.0
                    };

                    if ratio <= 0.5 {
                        // Low deletion ratio → update deletion vectors in-place
                        self.pending_rows.store(0, Ordering::SeqCst);
                        // Also persist delta store if it has pending changes
                        if self.has_pending_deltas() {
                            let _ = self.save_delta_store();
                        }
                        return self.save_deletion_vectors();
                    }
                    // High deletion ratio → full rewrite to reclaim space (fall through)
                }
            }
        }

        self.pending_rows.store(0, Ordering::SeqCst);
        let result = self.save_v4();
        // After full rewrite, clear delta store (deltas are now in the base file)
        if result.is_ok() {
            let _ = self.clear_delta_store();
            // WAL checkpoint: all data is persisted, truncate WAL to prevent unbounded growth
            self.checkpoint_wal();
        }
        result
    }

    /// Force a full base-file rewrite from the current in-memory state.
    ///
    /// SQL DML paths use this when later statements in the same call must observe a
    /// fully materialized base table instead of append-only spill sidecars.
    pub fn save_full(&self) -> io::Result<()> {
        if self.in_memory {
            self.pending_rows.store(0, Ordering::SeqCst);
            return Ok(());
        }
        self.pending_rows.store(0, Ordering::SeqCst);
        let result = self.save_v4();
        if result.is_ok() {
            let _ = self.clear_delta_store();
            self.checkpoint_wal();
            *self.delta_file.write() = None;
            let delta_path = Self::delta_path(&self.path);
            let _ = std::fs::remove_file(&delta_path);
            let _ = std::fs::remove_file(Self::delta_meta_path(&delta_path));
            DELTA_NUMERIC_RANGE_CACHE.write().remove(&delta_path);
        }
        result
    }

    /// Checkpoint WAL: truncate the WAL file after a successful save.
    /// All WAL records are now redundant since data is fully persisted to .apex.
    fn checkpoint_wal(&self) {
        let mut wal_writer = self.wal_writer.write();
        if wal_writer.is_some() {
            // Drop the existing writer to release file handle
            *wal_writer = None;
            // Recreate WAL file (truncates old content)
            let wal_path = Self::wal_path(&self.path);
            let next_id = self.next_id.load(Ordering::SeqCst);
            if let Ok(writer) = super::incremental::WalWriter::create(&wal_path, next_id) {
                *wal_writer = Some(writer);
            }
        }
        // Clear WAL buffer
        let mut wal_buffer = self.wal_buffer.write();
        wal_buffer.clear();
    }

    // ========================================================================
    // V4 Row Group Format — Save / Open / Append
    // ========================================================================

    /// Slice a null bitmap for a contiguous row range [start, end).
    /// OPTIMIZATION: uses bulk memcpy when start is byte-aligned.
    fn slice_null_bitmap(nulls: &[u8], start: usize, end: usize) -> Vec<u8> {
        let count = end.saturating_sub(start);
        if count == 0 || nulls.is_empty() {
            return vec![0u8; (count + 7) / 8];
        }
        let result_len = (count + 7) / 8;
        if start % 8 == 0 {
            let src_byte = start / 8;
            let copy_len = result_len.min(nulls.len().saturating_sub(src_byte));
            let mut result = vec![0u8; result_len];
            if copy_len > 0 {
                result[..copy_len].copy_from_slice(&nulls[src_byte..src_byte + copy_len]);
            }
            let tail_bits = count % 8;
            if tail_bits > 0 && result_len > 0 {
                result[result_len - 1] &= (1u8 << tail_bits) - 1;
            }
            return result;
        }
        let mut result = vec![0u8; result_len];
        for i in 0..count {
            let ob = (start + i) / 8;
            let obit = (start + i) % 8;
            if ob < nulls.len() && (nulls[ob] >> obit) & 1 == 1 {
                result[i / 8] |= 1 << (i % 8);
            }
        }
        result
    }

    /// Reorder a null bitmap by `order`: output row `i` takes input row `order[i]`.
    ///
    /// Companion to `slice_null_bitmap` for the reordering `save_v4` performs when
    /// the buffered rows are not in ascending ID order.
    fn gather_null_bitmap(nulls: &[u8], order: &[usize]) -> Vec<u8> {
        let mut result = vec![0u8; (order.len() + 7) / 8];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            let ob = old_idx / 8;
            let obit = old_idx % 8;
            if ob < nulls.len() && (nulls[ob] >> obit) & 1 == 1 {
                result[new_idx / 8] |= 1 << (new_idx % 8);
            }
        }
        result
    }

    /// Save in V4 Row Group format.
    /// Splits data into Row Groups of DEFAULT_ROW_GROUP_SIZE rows each.
    /// Each RG is self-contained with IDs, deletion vector, and per-column data.
    ///
    /// V4 File Layout:
    /// ```text
    /// [Header 256B] [RG0] [RG1] ... [V4Footer]
    /// ```
    pub fn save_v4(&self) -> io::Result<()> {
        // One base-file rewrite at a time per table: the scratch file is
        // published with `rename`, so overlapping rewrites could otherwise
        // publish out of order (losing the newer snapshot) or find their scratch
        // file already consumed by the other participant.
        let _rewrite_guard = crate::storage::table_save_lock::rewrite_lock(&self.path);
        self.mmap_cache.write().invalidate();
        self.invalidate_page_cache();
        *self.file.write() = None;
        *self.write_file.write() = None;
        // On Windows, active mmaps prevent file truncate/write (OS error 1224).
        // Must invalidate ALL caches (engine cache + insert_cache + schema_cache + executor STORAGE_CACHE).
        // On Unix/Linux, only executor cache needs invalidation (mmaps don't block writes).
        #[cfg(target_os = "windows")]
        super::engine::engine().invalidate(&self.path);
        crate::storage::epoch::bump(&self.path);

        // Always publish through a private scratch file and rename it over the
        // table. A fresh table used to be written straight into the live path
        // with `truncate(true)`, which exposed an empty or half-written file to
        // any concurrent reader: mapping it failed with `Empty file`, and a
        // reader that had already mapped the path raced the next truncate into
        // a SIGBUS.
        let tmp_path = atomic_rewrite_tmp_path(&self.path);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        // On Windows, larger write buffers reduce syscall overhead significantly.
        #[cfg(windows)]
        let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, file);
        #[cfg(not(windows))]
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        // Phase 1: Build filtered (active) data under read guards.
        // This produces clean flat columns/ids/nulls with deleted rows removed
        // and missing columns padded. Used for both disk write and in-memory state.
        let mut active_ids: Vec<u64>;
        let mut active_columns: Vec<ColumnData>;
        let mut active_nulls: Vec<Vec<u8>>;
        let active_count: usize;
        let col_count: usize;
        let schema_clone: OnDemandSchema;

        {
            let schema = self.schema.read();
            let ids = self.ids.read();
            let columns = self.columns.read();
            let nulls = self.nulls.read();
            let deleted = self.deleted.read();

            col_count = schema.column_count();
            schema_clone = schema.clone();
            let has_deleted = deleted.iter().any(|&b| b != 0);

            if has_deleted {
                let indices: Vec<usize> = (0..ids.len())
                    .filter(|&i| {
                        let byte_idx = i / 8;
                        let bit_idx = i % 8;
                        byte_idx >= deleted.len() || (deleted[byte_idx] >> bit_idx) & 1 == 0
                    })
                    .collect();
                active_ids = indices.iter().map(|&i| ids[i]).collect();
                active_count = indices.len();

                active_columns = Vec::with_capacity(col_count);
                active_nulls = Vec::with_capacity(col_count);
                for col_idx in 0..col_count {
                    // Filter column data
                    if col_idx < columns.len() {
                        active_columns.push(columns[col_idx].filter_by_indices(&indices));
                    } else {
                        active_columns.push(Self::create_default_column(
                            schema.columns[col_idx].1,
                            active_count,
                        ));
                    }
                    // Filter null bitmap
                    let orig_nulls = nulls.get(col_idx).map(|v| v.as_slice()).unwrap_or(&[]);
                    let null_len = (active_count + 7) / 8;
                    let mut nb = vec![0u8; null_len];
                    for (new_idx, &old_idx) in indices.iter().enumerate() {
                        let ob = old_idx / 8;
                        let obit = old_idx % 8;
                        if ob < orig_nulls.len() && (orig_nulls[ob] >> obit) & 1 == 1 {
                            nb[new_idx / 8] |= 1 << (new_idx % 8);
                        }
                    }
                    active_nulls.push(nb);
                }
            } else {
                active_ids = ids.to_vec();
                active_count = ids.len();

                active_columns = Vec::with_capacity(col_count);
                active_nulls = Vec::with_capacity(col_count);
                for col_idx in 0..col_count {
                    if col_idx < columns.len() {
                        active_columns.push(columns[col_idx].clone());
                    } else {
                        active_columns.push(Self::create_default_column(
                            schema.columns[col_idx].1,
                            active_count,
                        ));
                    }
                    active_nulls.push(nulls.get(col_idx).map(|v| v.to_vec()).unwrap_or_default());
                }
            }
        } // All read guards dropped here

        // Row groups must keep their IDs ascending. Point lookups pick a group by
        // `[min_id, max_id]` and then locate the row with a direct `id - min_id`
        // guess plus a binary search over the group's ID section, so an unsorted
        // group makes some of its rows unreachable (a `replace()` re-appends a
        // reused ID, which is exactly how an unsorted group appears). Sorting here
        // is also stable for the caller: it puts a replaced row back at its ID
        // position instead of at the end of the table.
        if !active_ids.windows(2).all(|pair| pair[0] < pair[1]) {
            let mut order: Vec<usize> = (0..active_ids.len()).collect();
            order.sort_unstable_by_key(|&idx| active_ids[idx]);
            active_ids = order.iter().map(|&idx| active_ids[idx]).collect();
            active_columns = active_columns
                .iter()
                .map(|column| column.filter_by_indices(&order))
                .collect();
            active_nulls = active_nulls
                .iter()
                .map(|bitmap| Self::gather_null_bitmap(bitmap, &order))
                .collect();
        }

        // Phase 2: Write V4 format from active data (no lock contention).
        let adaptive_rg_size =
            Self::compute_adaptive_row_group_size(
                &schema_clone,
                &active_columns,
                active_count,
                self.compression(),
            );
        {
            let mut header = self.header.write();
            header.row_group_size = adaptive_rg_size;
        }
        let rg_size = adaptive_rg_size as usize;

        // Write placeholder header
        writer.write_all(&[0u8; HEADER_SIZE])?;

        // Write Row Groups
        let mut rg_metas: Vec<RowGroupMeta> = Vec::new();
        let mut all_zone_maps: RgZoneMaps = Vec::new();
        let mut all_rg_col_offsets: Vec<Vec<u32>> = Vec::new();
        let mut all_chunk_tables: RgChunkTables = Vec::new();
        let mut actual_col_types: Vec<ColumnType> = Vec::new();
        let mut chunk_start = 0;

        while chunk_start < active_count || (active_count == 0 && rg_metas.is_empty()) {
            let chunk_end = (chunk_start + rg_size).min(active_count);
            let chunk_rows = chunk_end - chunk_start;

            // Handle empty table — write one empty RG
            if active_count == 0 && rg_metas.is_empty() {
                let rg_offset = writer.stream_position()?;
                writer.write_all(MAGIC_ROW_GROUP)?;
                writer.write_all(&0u32.to_le_bytes())?;
                writer.write_all(&(col_count as u32).to_le_bytes())?;
                writer.write_all(&0u64.to_le_bytes())?;
                writer.write_all(&0u64.to_le_bytes())?;
                writer.write_all(&[0u8; 4])?;
                let rg_end = writer.stream_position()?;
                rg_metas.push(RowGroupMeta {
                    offset: rg_offset,
                    data_size: rg_end - rg_offset,
                    row_count: 0,
                    min_id: 0,
                    max_id: 0,
                    deletion_count: 0,
                });
                break;
            }

            let rg_offset = writer.stream_position()?;
            let chunk_ids = &active_ids[chunk_start..chunk_end];
            let min_id = chunk_ids.iter().copied().min().unwrap_or(0);
            let max_id = chunk_ids.iter().copied().max().unwrap_or(0);
            let id_encoding =
                rg_id_encoding_for(chunk_ids, implicit_ids_allowed(&self.path));
            let id_section_len = rg_id_section_len(chunk_rows, id_encoding);
            let encoding_options = self.column_encoding_options();

            // Serialize RG body to buffer (IDs + deletion vector + columns)
            let is_single_rg = chunk_start == 0 && chunk_end == active_count;
            let null_bitmap_len = (chunk_rows + 7) / 8;
            let mut body_buf: Vec<u8> = Vec::with_capacity(id_section_len + chunk_rows * col_count);
            let mut col_ends: Vec<usize> = Vec::with_capacity(col_count);
            let mut col_ranges: Vec<(usize, usize)> = Vec::with_capacity(col_count);
            {
                let mut body_writer = std::io::Cursor::new(&mut body_buf);

                if id_encoding == RG_IDS_PLAIN {
                    let id_bytes = unsafe {
                        std::slice::from_raw_parts(
                            chunk_ids.as_ptr() as *const u8,
                            chunk_ids.len() * 8,
                        )
                    };
                    body_writer.write_all(id_bytes)?;
                }

                // Deletion vector (all zeros — fresh save, no deletes)
                let del_vec_len = (chunk_rows + 7) / 8;
                body_writer.write_all(&vec![0u8; del_vec_len])?;

                // Columns
                let mut rg_col_offsets: Vec<u32> = Vec::with_capacity(col_count);
                for col_idx in 0..col_count {
                    let chunk_col_owned;
                    let chunk_col_ref: &ColumnData = if is_single_rg {
                        &active_columns[col_idx]
                    } else {
                        chunk_col_owned =
                            active_columns[col_idx].slice_range(chunk_start, chunk_end);
                        &chunk_col_owned
                    };

                    // Dict-encode low-cardinality string columns for disk. JSON
                    // columns share the string body format but must keep their
                    // logical type in the footer, and a dictionary body would
                    // expose the columns as plain StringDict to readers.
                    let declared_type = schema_clone.columns[col_idx].1;
                    let dict_encoded = if rg_metas.is_empty() {
                        if declared_type == ColumnType::String {
                            Self::dict_encode_if_smaller(chunk_col_ref)
                        } else {
                            None
                        }
                    } else if matches!(actual_col_types.get(col_idx), Some(ColumnType::StringDict))
                    {
                        chunk_col_ref.to_dict_encoded()
                    } else {
                        None
                    };
                    let processed = dict_encoded.as_ref().unwrap_or(chunk_col_ref);

                    // Track actual type for footer schema
                    if rg_metas.is_empty() {
                        let actual_type = match processed {
                            ColumnData::StringDict { .. } => ColumnType::StringDict,
                            // The encoder is allowed to *drop* dictionary encoding --
                            // `dict_encode_if_smaller` declines below 1000 rows, which a
                            // compaction after a delete can cross. The footer must then
                            // record a plain string: readers that take the column type
                            // from the schema instead of the body's encoding tag (the
                            // length-prefixed row groups do) would otherwise parse plain
                            // bytes as a dictionary and silently return '' or fail with
                            // "StringDict dict_offsets truncated".
                            ColumnData::String { .. } => {
                                if schema_clone.columns[col_idx].1 == ColumnType::Json {
                                    ColumnType::Json
                                } else {
                                    ColumnType::String
                                }
                            }
                            _ => schema_clone.columns[col_idx].1,
                        };
                        actual_col_types.push(actual_type);
                    }

                    // Record body offset of this column's null bitmap for RCIX
                    rg_col_offsets.push(body_writer.position() as u32);

                    // Null bitmap
                    if is_single_rg && active_nulls[col_idx].len() == null_bitmap_len {
                        body_writer.write_all(&active_nulls[col_idx])?;
                    } else {
                        let chunk_nulls =
                            Self::slice_null_bitmap(&active_nulls[col_idx], chunk_start, chunk_end);
                        body_writer.write_all(&chunk_nulls)?;
                    }
                    write_column_encoded(
                        processed,
                        schema_clone.columns[col_idx].1,
                        &mut body_writer,
                        encoding_options,
                    )?;
                    col_ends.push(body_writer.position() as usize);
                }
                for idx in 0..col_count {
                    col_ranges.push((rg_col_offsets[idx] as usize, col_ends[idx]));
                }
            }

            // A compressed group may store each column as its own frame (see
            // `encode_rg_body`); the returned offsets always describe the flat
            // body, which is what readers address. The layout is table-wide: the
            // first group decides and every later group follows.
            let layout = table_uses_chunk_layout(&all_chunk_tables);
            let (compress_flag, disk_body, body_chunks, rg_col_offsets) =
                encode_rg_body_with_layout(body_buf, &col_ranges, self.compression(), layout)?;
            all_rg_col_offsets.push(rg_col_offsets);
            let encoding_version = if body_chunks.is_some() {
                RG_CHUNKED_ENCODING_VERSION
            } else {
                RG_ENCODING_VERSION
            };
            all_chunk_tables.push(match body_chunks {
                Some(cols) => cols.into_iter().map(Some).collect(),
                None => Vec::new(),
            });

            // RG header (32 bytes) — byte 28 = compression flag, byte 29 = encoding version
            writer.write_all(MAGIC_ROW_GROUP)?;
            writer.write_all(&(chunk_rows as u32).to_le_bytes())?;
            writer.write_all(&(col_count as u32).to_le_bytes())?;
            writer.write_all(&min_id.to_le_bytes())?;
            writer.write_all(&max_id.to_le_bytes())?;
            writer.write_all(&[compress_flag, encoding_version, id_encoding, 0])?;

            // RG body (possibly compressed)
            writer.write_all(&disk_body)?;

            // Zone maps describe the same rows and the same null bitmaps as
            // the column bodies above, so `has_nulls` reflects the real bitmap.
            all_zone_maps.push(compute_rg_zone_maps(
                &active_columns,
                &active_nulls,
                chunk_start,
                chunk_end,
            ));

            let rg_end = writer.stream_position()?;
            rg_metas.push(RowGroupMeta {
                offset: rg_offset,
                data_size: rg_end - rg_offset,
                row_count: chunk_rows as u32,
                min_id,
                max_id,
                deletion_count: 0,
            });

            chunk_start = chunk_end;
        }

        // Build modified schema with actual types (StringDict if dict-encoded)
        // IMPORTANT: preserve constraints from the original schema
        let modified_schema = if !actual_col_types.is_empty() {
            let mut ms = OnDemandSchema::new();
            for (col_idx, (col_name, _)) in schema_clone.columns.iter().enumerate() {
                ms.add_column(col_name, actual_col_types[col_idx]);
            }
            // Copy constraints from original schema
            ms.constraints = schema_clone.constraints.clone();
            ms.vector_derivations = schema_clone.vector_derivations.clone();
            ms
        } else {
            schema_clone.clone()
        };

        // Write V4 footer
        let footer_offset = writer.stream_position()?;
        let chunked_groups = all_chunk_tables
            .iter()
            .any(|cols| cols.iter().any(Option::is_some));
        let footer = V4Footer {
            schema: modified_schema,
            row_groups: rg_metas.clone(),
            zone_maps: all_zone_maps,
            col_offsets: all_rg_col_offsets,
            chunk_tables: std::sync::Arc::new(all_chunk_tables),
        };
        writer.write_all(&footer.to_bytes())?;
        writer.flush()?;

        if self.durability == super::DurabilityLevel::Max {
            writer.get_ref().sync_all()?;
        }

        // Seek back to fix header
        {
            let mut header = self.header.write();
            header.version = if chunked_groups {
                // A chunked group is a V5-only row-group revision even when the
                // table carries no narrow `Float32` column.
                FORMAT_VERSION_V5
            } else {
                self.required_format_version()
            };
            header.row_count = active_count as u64;
            header.column_count = col_count as u32;
            header.footer_offset = footer_offset;
            header.row_group_count = rg_metas.len() as u32;
            header.schema_offset = 0;
            header.column_index_offset = 0;
            header.id_column_offset = 0;
        }
        self.cached_footer_offset
            .store(footer_offset, Ordering::Release);
        let header = self.header.read();
        let writer_inner = writer.get_mut();
        writer_inner.seek(SeekFrom::Start(0))?;
        writer_inner.write_all(&header.to_bytes())?;
        writer_inner.flush()?;

        // Ensure all data is on disk before the atomic rename
        if self.durability != super::DurabilityLevel::Fast {
            writer_inner.sync_all()?;
        }

        drop(header);
        drop(writer);
        // Phase 3: Atomic rename .tmp → .apex
        // POSIX rename is atomic; on crash the original file remains intact.
        // On Windows, retry on transient failures from antivirus / Search Indexer / cloud sync
        // that may briefly hold a sharing lock on the destination file.
        #[cfg(windows)]
        {
            let mut last_err = None;
            for attempt in 0u64..5 {
                match std::fs::rename(&tmp_path, &self.path) {
                    Ok(()) => {
                        last_err = None;
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        if attempt < 4 {
                            std::thread::sleep(std::time::Duration::from_millis(
                                10 * (attempt + 1),
                            ));
                        }
                    }
                }
            }
            if let Some(e) = last_err {
                return Err(e);
            }
        }
        #[cfg(not(windows))]
        std::fs::rename(&tmp_path, &self.path)?;

        // Write column stats sidecar for O(1) aggregation fast path
        self.write_col_stats_sidecar(&schema_clone, &active_columns);

        // OPTIMIZATION: compute max_id BEFORE moving active_ids (avoids re-reading after write)
        let max_active_id = active_ids.iter().max().copied().unwrap_or(0);

        *self.column_index.write() = Vec::new();
        *self.ids.write() = active_ids;
        *self.columns.write() = active_columns;
        *self.nulls.write() = active_nulls;
        let del_len = (active_count + 7) / 8;
        *self.deleted.write() = vec![0u8; del_len];
        *self.id_to_idx.write() = None;
        self.mmap_cache.write().invalidate();
        self.invalidate_page_cache();

        self.active_count
            .store(active_count as u64, Ordering::SeqCst);
        // save_v4 physically removes deleted rows; persisted = active
        self.persisted_row_count
            .store(active_count as u64, Ordering::SeqCst);
        // Keep the cached footer aligned with the file just written. Linux
        // eagerly recreates the mmap below, so leaving the pre-save placeholder
        // cached would make footer readers treat every loaded base row as an
        // unflushed row.
        *self.v4_footer.write() = Some(footer);
        // Mark base as loaded — all data is now in memory after full rewrite
        self.v4_base_loaded.store(true, Ordering::SeqCst);
        let candidate = max_active_id + 1;
        let current = self.next_id.load(Ordering::SeqCst);
        if candidate > current {
            self.next_id.store(candidate, Ordering::SeqCst);
        }

        let file = open_for_sequential_read(&self.path)?;
        *self.file.write() = Some(file);

        if self.durability == super::DurabilityLevel::Fast {
            self.mark_main_sync_pending();
        } else {
            self.clear_main_sync_pending();
        }

        // On Linux and Windows, eagerly create the mmap so the next read avoids lazy-creation
        // overhead. On Linux this eliminates lazy mmap setup; on Windows this triggers the
        // prefault loop in MmapCache::get_or_create so subsequent queries avoid page faults.
        #[cfg(any(target_os = "linux", windows))]
        {
            let file_guard = self.file.read();
            if let Some(f) = file_guard.as_ref() {
                let _ = self.mmap_cache.write().get_or_create(f);
            }
        }

        Ok(())
    }

    /// Established element count of a fixed-size vector column.
    ///
    /// Every row of every row group of one column must carry the same
    /// dimension: the physical layout is a fixed stride, so a row with a
    /// different dimension would misalign every following row. Writers call
    /// this before appending and reject a mismatch.
    ///
    /// In-memory (unflushed) data wins; otherwise the first persisted row of
    /// the column is decoded, which also covers compressed row groups.
    pub(crate) fn established_vector_dim(&self, col_name: &str) -> io::Result<Option<u32>> {
        let dtype = match self.schema.read().get_index(col_name) {
            Some(idx) => {
                let schema = self.schema.read();
                schema.columns[idx].1
            }
            None => return Ok(None),
        };
        if dtype.vector_codec().is_none()
            && !matches!(
                dtype,
                ColumnType::FixedList | ColumnType::Float16List | ColumnType::BFloat16List
            )
        {
            return Ok(None);
        }
        {
            let columns = self.columns.read();
            if let Some(idx) = self.schema.read().get_index(col_name) {
                if let Some(col) = columns.get(idx) {
                    if let Some(dim) = col.vector_dim() {
                        return Ok(Some(dim));
                    }
                }
            }
        }
        if self.persisted_row_count.load(Ordering::SeqCst) == 0 {
            return Ok(None);
        }
        let read = self.read_columns(Some(&[col_name]), 0, Some(1))?;
        Ok(read.get(col_name).and_then(|col| col.vector_dim()))
    }

    /// Write the initial V4 file for a freshly created table in one shot.
    ///
    /// The byte layout is identical to what `save_v4` produces for an empty
    /// table (256-byte header + one empty row group + footer + trailer), but
    /// avoids the BufWriter/seek/reopen pipeline that dominates small-file
    /// DDL latency. In-memory state is updated so the returned storage stays
    /// fully usable (tests and CTAS/ALTER reuse it).
    pub(crate) fn save_initial_file(&self) -> io::Result<()> {
        let schema = self.schema.read().clone();
        let col_count = schema.column_count() as u32;

        let mut header = self.header.read().clone();
        header.version = FORMAT_VERSION_V4;
        header.row_count = 0;
        header.column_count = col_count;
        header.row_group_count = 1;
        header.schema_offset = 0;
        header.column_index_offset = 0;
        header.id_column_offset = 0;

        // One empty row group: magic + 0 rows + col_count + min/max + flags.
        let rg_offset = HEADER_SIZE as u64;
        let mut body = Vec::with_capacity(32);
        body.extend_from_slice(MAGIC_ROW_GROUP);
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&col_count.to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes());
        body.extend_from_slice(&[RG_COMPRESS_NONE, 1, RG_IDS_PLAIN, 0]);

        let footer_offset = rg_offset + body.len() as u64;
        header.footer_offset = footer_offset;
        let footer = V4Footer {
            schema,
            row_groups: vec![RowGroupMeta {
                offset: rg_offset,
                data_size: body.len() as u64,
                row_count: 0,
                min_id: 0,
                max_id: 0,
                deletion_count: 0,
            }],
            zone_maps: Vec::new(),
            col_offsets: Vec::new(),
            chunk_tables: std::sync::Arc::new(Vec::new()),
        };
        let footer_bytes = footer.to_bytes();

        let mut file_bytes =
            Vec::with_capacity(HEADER_SIZE + body.len() + footer_bytes.len() + 16);
        file_bytes.extend_from_slice(&header.to_bytes());
        file_bytes.extend_from_slice(&body);
        file_bytes.extend_from_slice(&footer_bytes);
        file_bytes.extend_from_slice(&(footer_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(b"APXFOOT\0");
        std::fs::write(&self.path, &file_bytes)?;

        // Mirror the save_v4 in-memory state so the storage stays usable.
        *self.header.write() = header;
        self.cached_footer_offset
            .store(footer_offset, Ordering::Release);
        *self.column_index.write() = Vec::new();
        *self.ids.write() = Vec::new();
        *self.columns.write() = Vec::new();
        *self.nulls.write() = Vec::new();
        *self.deleted.write() = Vec::new();
        *self.id_to_idx.write() = None;
        self.mmap_cache.write().invalidate();
        self.invalidate_page_cache();
        self.active_count.store(0, Ordering::SeqCst);
        self.persisted_row_count.store(0, Ordering::SeqCst);
        self.v4_base_loaded.store(true, Ordering::SeqCst);
        self.next_id
            .store(crate::storage::FIRST_ROW_ID, Ordering::SeqCst);

        let file = open_for_sequential_read(&self.path)?;
        *self.file.write() = Some(file);
        if self.durability == super::DurabilityLevel::Fast {
            self.mark_main_sync_pending();
        } else {
            self.sync_main_file_data()?;
            self.clear_main_sync_pending();
        }
        Ok(())
    }

    /// Open a V4 file: read footer, then load all RG data into flat columns.
    /// Used by write operations (drop_column, etc.) that need full data in memory,
    /// and by tests. Production reads use mmap on-demand reading instead.
    pub fn open_v4_data(&self) -> io::Result<()> {
        let header = self.header.read();
        if header.footer_offset == 0 {
            return Err(err_data("V4 file has no footer"));
        }
        let footer_offset = header.footer_offset;
        drop(header);

        // Read footer from file
        let file_guard = self.file.read();
        let file = file_guard
            .as_ref()
            .ok_or_else(|| err_not_conn("File not open for V4 read"))?;
        let mut mmap = self.mmap_cache.write();

        // Read footer
        let file_len = std::fs::metadata(&self.path)?.len();
        let footer_byte_count = (file_len - footer_offset) as usize;
        let mut footer_bytes = vec![0u8; footer_byte_count];
        mmap.read_at(file, &mut footer_bytes, footer_offset)?;
        let footer = V4Footer::from_bytes(&footer_bytes)?;

        // Update schema from footer
        *self.schema.write() = footer.schema.clone();
        let col_count = footer.schema.column_count();

        // Compute total rows from RG metadata (header.row_count stores active count,
        // but RGs may contain deleted rows that are still physically present)
        let total_rows: usize = footer
            .row_groups
            .iter()
            .map(|rg| rg.row_count as usize)
            .sum();

        // Allocate flat columns
        let mut all_ids: Vec<u64> = Vec::with_capacity(total_rows);
        let mut all_columns: Vec<ColumnData> = (0..col_count)
            .map(|i| ColumnData::new(footer.schema.columns[i].1))
            .collect();
        let mut all_nulls: Vec<Vec<u8>> = vec![Vec::new(); col_count];
        let mut all_deleted: Vec<u8> = Vec::new(); // flat deletion bitmap

        // Read each Row Group as a byte buffer, parse sequentially
        let mut max_id_seen: u64 = 0;
        let mut total_deleted: u64 = 0;
        for rg_meta in &footer.row_groups {
            if rg_meta.row_count == 0 {
                continue;
            }
            let rg_rows = rg_meta.row_count as usize;
            let rg_size = rg_meta.data_size as usize;

            // Read entire RG into buffer
            let mut rg_buf = vec![0u8; rg_size];
            mmap.read_at(file, &mut rg_buf, rg_meta.offset)?;

            // Check compression flag at RG header byte 28, encoding version at byte 29
            let compress_flag = if rg_buf.len() >= 32 {
                rg_buf[28]
            } else {
                RG_COMPRESS_NONE
            };
            let encoding_version = if rg_buf.len() >= 32 { rg_buf[29] } else { 0 };
            let id_encoding = rg_buf.get(30).copied().unwrap_or(RG_IDS_PLAIN);

            // Get the body bytes (after 32-byte RG header), decompressing if needed
            let decompressed_buf = self.decompressed_rg_body(
                rg_meta.offset,
                rg_meta.offset + rg_meta.data_size,
                compress_flag,
                rg_buf.get(32..).unwrap_or(&[]),
            )?;
            let body: &[u8] = decompressed_buf
                .as_ref()
                .map(|buf| buf.as_slice())
                .unwrap_or(rg_buf.get(32..).unwrap_or(&[]));
            let mut pos: usize = 0;

            // Parse IDs — OPTIMIZATION: bulk memcpy instead of per-element loop
            let ids_before = all_ids.len();
            let id_byte_len = rg_id_section_len(rg_rows, id_encoding);
            all_ids.resize(ids_before + rg_rows, 0);
            if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                for (offset, id_slot) in all_ids[ids_before..].iter_mut().enumerate() {
                    *id_slot = rg_meta.min_id + offset as u64;
                }
            } else {
                if id_byte_len > body.len() {
                    return Err(err_data("RG ID section truncated"));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        body[pos..].as_ptr(),
                        all_ids[ids_before..].as_mut_ptr() as *mut u8,
                        id_byte_len,
                    );
                }
            }
            if rg_meta.max_id > max_id_seen {
                max_id_seen = rg_meta.max_id;
            }
            pos += id_byte_len;

            // Read deletion vector and merge into flat bitmap
            let del_vec_len = (rg_rows + 7) / 8;
            let del_bytes = &body[pos..pos + del_vec_len];
            let needed_len = (ids_before + rg_rows + 7) / 8;
            if all_deleted.len() < needed_len {
                all_deleted.resize(needed_len, 0);
            }
            if ids_before % 8 == 0 {
                let dest_byte = ids_before / 8;
                let copy_len = del_vec_len.min(all_deleted.len() - dest_byte);
                all_deleted[dest_byte..dest_byte + copy_len]
                    .copy_from_slice(&del_bytes[..copy_len]);
            } else {
                for i in 0..rg_rows {
                    if (del_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                        let flat_idx = ids_before + i;
                        all_deleted[flat_idx / 8] |= 1 << (flat_idx % 8);
                    }
                }
            }
            total_deleted += rg_meta.deletion_count as u64;
            pos += del_vec_len;

            // Parse columns
            let null_bitmap_len = (rg_rows + 7) / 8;
            for col_idx in 0..col_count {
                if pos + null_bitmap_len > body.len() {
                    // Schema evolution: this Row Group predates the trailing
                    // column(s) (footer-only ALTER TABLE ADD COLUMN). Pad the
                    // remaining columns with all-NULL default values.
                    for pad_idx in col_idx..col_count {
                        let pad_type = footer.schema.columns[pad_idx].1;
                        let pad_col = Self::create_default_column(pad_type, rg_rows);
                        if pad_idx < all_columns.len() {
                            all_columns[pad_idx].append(&pad_col);
                        } else {
                            all_columns.push(pad_col);
                        }
                        let needed_len = (ids_before + rg_rows + 7) / 8;
                        if pad_idx < all_nulls.len() {
                            if all_nulls[pad_idx].len() < needed_len {
                                all_nulls[pad_idx].resize(needed_len, 0);
                            }
                            for i in 0..rg_rows {
                                let fi = ids_before + i;
                                all_nulls[pad_idx][fi / 8] |= 1 << (fi % 8);
                            }
                        } else {
                            let mut pad_nulls = vec![0u8; needed_len];
                            for i in 0..rg_rows {
                                let fi = ids_before + i;
                                pad_nulls[fi / 8] |= 1 << (fi % 8);
                            }
                            all_nulls.push(pad_nulls);
                        }
                    }
                    break;
                }
                // Read null bitmap
                let null_bytes = &body[pos..pos + null_bitmap_len];

                // Merge into flat nulls
                let flat_start = ids_before;
                let needed_len = (flat_start + rg_rows + 7) / 8;
                if all_nulls[col_idx].len() < needed_len {
                    all_nulls[col_idx].resize(needed_len, 0);
                }
                // OPTIMIZATION: bulk copy when flat_start is byte-aligned
                if flat_start % 8 == 0 {
                    let dest_byte = flat_start / 8;
                    let copy_len = null_bitmap_len.min(all_nulls[col_idx].len() - dest_byte);
                    all_nulls[col_idx][dest_byte..dest_byte + copy_len]
                        .copy_from_slice(&null_bytes[..copy_len]);
                } else {
                    for i in 0..rg_rows {
                        if (null_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                            let flat_idx = flat_start + i;
                            all_nulls[col_idx][flat_idx / 8] |= 1 << (flat_idx % 8);
                        }
                    }
                }
                pos += null_bitmap_len;

                // Parse column data (encoding-aware for version 1, plain for version 0)
                let col_type = footer.schema.columns[col_idx].1;
                let (col_data, consumed) = if rg_columns_are_encoded(encoding_version) {
                    read_column_encoded(&body[pos..], col_type)?
                } else {
                    ColumnData::from_bytes_typed(&body[pos..], col_type)?
                };
                pos += consumed;

                // Append to flat column
                all_columns[col_idx].append(&col_data);
            }
        }

        drop(mmap);
        drop(file_guard);

        // Decode StringDict columns back to plain String for in-memory use.
        // Dict encoding is a disk-only optimization; push_string/extend_strings
        // only work on ColumnData::String, so we must normalize here.
        {
            let mut schema_w = self.schema.write();
            for col_idx in 0..all_columns.len() {
                if matches!(&all_columns[col_idx], ColumnData::StringDict { .. }) {
                    let col = std::mem::replace(
                        &mut all_columns[col_idx],
                        ColumnData::new(ColumnType::String),
                    );
                    all_columns[col_idx] = col.decode_string_dict();
                    // Update schema type from StringDict → String
                    if col_idx < schema_w.columns.len() {
                        schema_w.columns[col_idx].1 = ColumnType::String;
                    }
                }
            }
        }

        // OPTIMIZATION: compute next_id from tracked max before moving all_ids
        let next_id = if max_id_seen > 0 {
            max_id_seen + 1
        } else {
            all_ids
                .iter()
                .max()
                .map(|&id| id + 1)
                .unwrap_or(crate::storage::FIRST_ROW_ID)
        };

        // Store flat data
        *self.ids.write() = all_ids;
        *self.columns.write() = all_columns;
        *self.nulls.write() = all_nulls;

        // Use deletion vectors read from disk (not all-zeros)
        let deleted_len = (total_rows + 7) / 8;
        if all_deleted.len() < deleted_len {
            all_deleted.resize(deleted_len, 0);
        }
        *self.deleted.write() = all_deleted;

        // Raise, never lower: the open path already folded the delta sidecar's
        // high-water mark into `next_id`, and a delta row can carry the highest
        // ID in the table. Storing the base-only value here handed the next
        // writer an ID the delta file already uses — an `INSERT` after a delete
        // overwrote that row instead of appending.
        let delta_next_id = {
            let delta_path = Self::delta_path(&self.path);
            if delta_path.exists() {
                Self::get_max_id_from_delta_fast(&delta_path)
                    .ok()
                    .map(|id| id.saturating_add(1))
                    .unwrap_or(next_id)
            } else {
                next_id
            }
        };
        let candidate = next_id.max(delta_next_id);
        let current = self.next_id.load(Ordering::SeqCst);
        if candidate > current {
            self.next_id.store(candidate, Ordering::SeqCst);
        }
        self.active_count
            .store(total_rows as u64 - total_deleted, Ordering::SeqCst);
        // Track actual on-disk row count (total rows in RGs, including deleted)
        self.persisted_row_count
            .store(total_rows as u64, Ordering::SeqCst);
        self.v4_base_loaded.store(true, Ordering::SeqCst);
        *self.id_to_idx.write() = None;

        Ok(())
    }

    /// Update only the V4 footer schema on disk (no data rewrite).
    /// Used for DDL operations (add/drop/rename column) when base data
    /// is not loaded into memory (mmap-only mode).
    pub fn update_v4_footer_schema(&self) -> io::Result<()> {
        let header = self.header.read();
        if !supported_file_version(header.version) || header.footer_offset == 0 {
            return Err(err_data("update_v4_footer_schema requires V4 format file"));
        }
        let footer_offset = header.footer_offset;
        drop(header);

        // Read existing footer from disk
        let file_len = std::fs::metadata(&self.path)?.len();
        let footer_bytes = {
            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open"))?;
            let mut mmap = self.mmap_cache.write();
            let size = (file_len - footer_offset) as usize;
            let mut buf = vec![0u8; size];
            mmap.read_at(file, &mut buf, footer_offset)?;
            buf
        };
        let mut footer = V4Footer::from_bytes(&footer_bytes)?;

        // Update footer schema from current in-memory schema
        let schema = self.schema.read();
        footer.schema = schema.clone();
        drop(schema);

        // Release mmap before writing. Only the footer bytes changed: the
        // point-read page cache keeps every page before it.
        self.mmap_cache.write().invalidate();
        self.invalidate_page_range(footer_offset, u64::MAX);
        self.invalidate_derived_read_caches();
        *self.file.write() = None;
        *self.write_file.write() = None;
        crate::storage::epoch::bump(&self.path);

        // Write updated footer at same offset (overwrite old footer)
        let mut file = OpenOptions::new().read(true).write(true).open(&self.path)?;
        let new_footer_bytes = footer.to_bytes();
        file.seek(SeekFrom::Start(footer_offset))?;
        file.write_all(&new_footer_bytes)?;
        // Write footer size + magic trailer
        file.write_all(&(new_footer_bytes.len() as u64).to_le_bytes())?;
        file.write_all(b"APXFOOT\0")?;
        file.flush()?;

        // Truncate file to remove any trailing data from old (possibly larger) footer
        let new_file_len = footer_offset + new_footer_bytes.len() as u64 + 16;
        file.set_len(new_file_len)?;

        // Update header column count (both in-memory and on-disk)
        {
            let mut header = self.header.write();
            header.column_count = footer.schema.column_count() as u32;
            // Write updated header to disk
            let mut hfile = OpenOptions::new().write(true).open(&self.path)?;
            hfile.write_all(&header.to_bytes())?;
            hfile.flush()?;
        }

        // Reopen file handle
        drop(file);
        let file = open_for_sequential_read(&self.path)?;
        *self.file.write() = Some(file);

        if self.durability == super::DurabilityLevel::Fast {
            self.mark_main_sync_pending();
        } else {
            self.sync_main_file_data()?;
            self.clear_main_sync_pending();
        }

        // Update the in-memory v4_footer cache so that subsequent reads
        // (e.g. to_arrow_batch_mmap via get_or_load_footer) see the new
        // column names immediately, even before the backend is evicted
        // from insert_cache.
        *self.v4_footer.write() = Some(footer);

        Ok(())
    }

    /// Update only the deletion vectors in existing Row Groups on disk.
    /// O(num_RGs) random writes instead of O(all_data) full rewrite.
    /// Also updates the footer's per-RG deletion_count and the header's row_count.
    fn save_deletion_vectors(&self) -> io::Result<()> {
        let header = self.header.read();
        if !supported_file_version(header.version) || header.footer_offset == 0 {
            return Err(err_data("save_deletion_vectors requires V4 format file"));
        }
        let footer_offset = header.footer_offset;
        drop(header);

        // Read existing footer
        let file_len = std::fs::metadata(&self.path)?.len();
        let footer_bytes = {
            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open"))?;
            let mut mmap = self.mmap_cache.write();
            let size = (file_len - footer_offset) as usize;
            let mut buf = vec![0u8; size];
            mmap.read_at(file, &mut buf, footer_offset)?;
            buf
        };
        let mut footer = V4Footer::from_bytes(&footer_bytes)?;

        // Check if any RG is compressed — if so, we cannot do in-place deletion
        // vector updates (the deletion vector is inside the compressed body).
        // Fall back to full rewrite via save_v4().
        {
            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open"))?;
            let mut mmap = self.mmap_cache.write();
            let mmap_ref = mmap.get_or_create(file)?;
            for rg_meta in &footer.row_groups {
                if rg_meta.row_count == 0 {
                    continue;
                }
                let rg_end = (rg_meta.offset + rg_meta.data_size) as usize;
                if rg_end <= mmap_ref.len() {
                    let rg_bytes = &mmap_ref[rg_meta.offset as usize..rg_end];
                    if rg_bytes.len() >= 32 && rg_bytes[28] != RG_COMPRESS_NONE {
                        // Compressed RG detected — must do full rewrite
                        drop(mmap);
                        drop(file_guard);
                        return self.save_v4();
                    }
                }
            }
        }

        // Only the header, the deletion-vector bytes of every row group and the
        // footer change, so the rest of the point-read page cache stays valid.
        let mut affected: Vec<(u64, u64)> = vec![(0, 1), (footer_offset, u64::MAX)];
        {
            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open"))?;
            for rg_meta in &footer.row_groups {
                let rg_rows = rg_meta.row_count as usize;
                if rg_rows == 0 {
                    continue;
                }
                let mut rg_header = [0u8; 32];
                pread_fallback(file, &mut rg_header, rg_meta.offset)?;
                let id_section_len = rg_id_section_len(rg_rows, rg_header[30]);
                let del_vec_offset = rg_meta.offset + 32 + id_section_len as u64;
                let del_vec_len = (rg_rows + 7) / 8;
                affected.push((del_vec_offset, del_vec_offset + del_vec_len as u64));
            }
        }
        self.mmap_cache.write().invalidate();
        self.invalidate_page_ranges(&affected);
        self.invalidate_derived_read_caches();
        *self.file.write() = None;
        *self.write_file.write() = None;
        crate::storage::epoch::bump(&self.path);

        let deleted = self.deleted.read();
        let mut file = OpenOptions::new().read(true).write(true).open(&self.path)?;

        // For each RG, write the updated deletion vector at its known offset
        let mut flat_row_start: usize = 0;
        let mut total_active: u64 = 0;
        for rg_meta in footer.row_groups.iter_mut() {
            let rg_rows = rg_meta.row_count as usize;
            if rg_rows == 0 {
                continue;
            }

            let mut rg_header = [0u8; 32];
            file.seek(SeekFrom::Start(rg_meta.offset))?;
            file.read_exact(&mut rg_header)?;
            let id_section_len = rg_id_section_len(rg_rows, rg_header[30]);
            let del_vec_offset = rg_meta.offset + 32 + id_section_len as u64;
            let del_vec_len = (rg_rows + 7) / 8;

            // Extract this RG's slice from the flat deleted bitmap
            let rg_del_vec =
                Self::slice_null_bitmap(&deleted, flat_row_start, flat_row_start + rg_rows);

            // Count deleted rows in this RG
            let mut del_count: u32 = 0;
            for i in 0..rg_rows {
                if (rg_del_vec[i / 8] >> (i % 8)) & 1 == 1 {
                    del_count += 1;
                }
            }
            rg_meta.deletion_count = del_count;
            total_active += (rg_rows as u32 - del_count) as u64;

            // Write deletion vector to disk
            file.seek(SeekFrom::Start(del_vec_offset))?;
            file.write_all(&rg_del_vec[..del_vec_len])?;

            flat_row_start += rg_rows;
        }
        drop(deleted);

        // Rewrite footer with updated deletion_counts
        file.seek(SeekFrom::Start(footer_offset))?;
        let new_footer_bytes = footer.to_bytes();
        file.write_all(&new_footer_bytes)?;
        // Truncate in case new footer is shorter (shouldn't happen in deletion-only paths).
        // Skipped on Windows: set_len fails with ERROR_USER_MAPPED_FILE (os error 1224) when
        // any mmap is open. Footer size never changes in deletion-only operations, so this
        // is a safe no-op to skip.
        let new_end = footer_offset + new_footer_bytes.len() as u64;
        #[cfg(not(target_os = "windows"))]
        file.set_len(new_end)?;
        file.flush()?;

        // Update header: row_count = active rows (matches save_v4 convention)
        {
            let mut header = self.header.write();
            header.row_count = total_active;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&header.to_bytes())?;
        }
        file.flush()?;
        drop(file);

        // Reopen file handle
        *self.file.write() = Some(open_for_sequential_read(&self.path)?);

        // Keep the cached footer in step with the file that was just rewritten: it
        // still carried the pre-delete `deletion_count` values, so every later read
        // on this instance believed the rows were alive. Anything that derives
        // deletion state from the footer inherits that mistake -- the cached group-by
        // aggregation does, which is how a deleted row kept being counted (and why
        // the lane had to be refused for tables with deletions at all).
        *self.v4_footer.write() = Some(footer);

        if self.durability == super::DurabilityLevel::Fast {
            self.mark_main_sync_pending();
        } else {
            self.sync_main_file_data()?;
            self.clear_main_sync_pending();
        }

        Ok(())
    }

    /// Save after deletion-only operations (no new rows inserted).
    ///
    /// This bypasses the broken logic in `save()` which conflates "IDs loaded from disk
    /// for deletion lookup" with "truly new rows needing append". After a deletion-only
    /// operation on a V4 mmap-only file, `ids` may be populated (by `ensure_ids_loaded_v4`)
    /// even though no new rows exist, causing `save()` to fall through to a full `save_v4()`
    /// rewrite. This method calls `save_deletion_vectors()` directly: O(num_RGs) random
    /// writes instead of a full O(all_data) rewrite.
    ///
    /// For compressed files (where deletion vectors are embedded in the compressed body),
    /// falls back to loading all data + `save_v4()`.
    pub fn save_delete_only(&self) -> io::Result<()> {
        if self.in_memory {
            return Ok(());
        }
        let header = self.header.read();
        let is_v4 = supported_file_version(header.version) && header.footer_offset > 0;
        drop(header);

        if !is_v4 {
            // Non-V4: fall through to normal save
            return self.save();
        }

        // Check if any RG is compressed — compressed RGs embed the deletion vector inside
        // the compressed body, so we cannot update it in-place.
        // NOTE: get_or_load_footer() acquires mmap_cache.write() internally; call it BEFORE
        // acquiring mmap_cache ourselves to avoid deadlock.
        let footer_opt = self.get_or_load_footer()?;
        let has_compression = if let Some(footer) = footer_opt {
            let file_guard = self.file.read();
            if let Some(file) = file_guard.as_ref() {
                let mut mmap = self.mmap_cache.write();
                if let Ok(mmap_ref) = mmap.get_or_create(file) {
                    footer.row_groups.iter().any(|rg| {
                        if rg.row_count == 0 {
                            return false;
                        }
                        let rg_start = rg.offset as usize;
                        rg_start + 32 <= mmap_ref.len()
                            && mmap_ref[rg_start + 28] != RG_COMPRESS_NONE
                    })
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if has_compression {
            // Compressed: deletion vectors live inside the compressed body, so
            // rewrite Row Group by Row Group via mmap (bounded memory) instead
            // of loading the whole table.
            self.pending_rows.store(0, Ordering::SeqCst);
            let result = self.rewrite_v4_active_rows();
            if result.is_ok() {
                let _ = self.clear_delta_store();
                self.checkpoint_wal();
            }
            result
        } else {
            // Uncompressed: fast in-place deletion vector update (O(num_RGs) writes)
            if self.has_pending_deltas() {
                let _ = self.save_delta_store();
            }
            self.save_deletion_vectors()
        }
    }

    /// Single-pass scan + mark deleted + save for numeric predicates.
    /// Returns `Some(newly_deleted_count)` on success, `None` if fast path unavailable
    /// (non-V4, compressed RGs, or column not found).
    ///
    /// Unlike delete_batch() + save_delete_only(), this never builds an id_to_idx HashMap.
    /// Instead it works directly with flat row indices derived from the mmap scan,
    /// merging new deletions with the on-disk deletion vector in one pass.
    pub fn delete_where_numeric_range_inplace(
        &self,
        col_name: &str,
        low: f64,
        high: f64,
    ) -> io::Result<Option<i64>> {
        let header = self.header.read();
        let is_v4 = supported_file_version(header.version) && header.footer_offset > 0;
        let footer_offset = header.footer_offset;
        drop(header);
        if !is_v4 {
            return Ok(None);
        }

        // Load footer (acquires mmap_cache internally — must be before we take our own lock)
        let footer_opt = self.get_or_load_footer()?;
        let mut footer = match footer_opt {
            Some(f) => f,
            None => return Ok(None),
        };

        let schema = &footer.schema;
        let col_idx = match schema.get_index(col_name) {
            Some(i) => i,
            None => return Ok(None),
        };
        let col_type = schema.columns[col_idx].1;
        let is_int = matches!(
            col_type,
            ColumnType::Int64
                | ColumnType::Int8
                | ColumnType::Int16
                | ColumnType::Int32
                | ColumnType::UInt8
                | ColumnType::UInt16
                | ColumnType::UInt32
                | ColumnType::UInt64
                | ColumnType::Timestamp
                | ColumnType::Date
        );
        let is_float = matches!(col_type, ColumnType::Float64 | ColumnType::Float32);
        if !is_int && !is_float {
            return Ok(None);
        }
        let low_i = low.ceil() as i64;
        let high_i = high.floor() as i64;

        // Per-RG: (del_vec_offset, new_del_bytes) for RGs that had new deletions
        struct RgWrite {
            del_vec_offset: u64,
            del_bytes: Vec<u8>,
            new_del_count: u32,
        }
        // Zone map updates to apply after the scan (can't mutate footer while iterating it)
        struct ZmUpdate {
            rg_i: usize,
            zm_pos: usize,
            new_min: i64,
            new_max: i64,
        }
        let mut rg_writes: Vec<(usize, RgWrite)> = Vec::new(); // (rg_i, write)
        let mut zm_updates: Vec<ZmUpdate> = Vec::new();
        let mut newly_deleted: i64 = 0;
        let mut new_total_active: u64 = 0;
        let mut can_fast_delete = true;

        {
            let file_guard = self.file.read();
            let file = match file_guard.as_ref() {
                Some(f) => f,
                None => return Ok(None),
            };
            let mut mmap = self.mmap_cache.write();
            let mmap_ref = match mmap.get_or_create(file) {
                Ok(m) => m,
                Err(_) => return Ok(None),
            };

            'rg_loop: for (rg_i, rg_meta) in footer.row_groups.iter().enumerate() {
                let rg_rows = rg_meta.row_count as usize;
                if rg_rows == 0 {
                    continue;
                }
                let del_vec_len = (rg_rows + 7) / 8;
                let null_bitmap_len = del_vec_len;

                // Skip fully-deleted RGs — nothing more can be deleted
                if rg_meta.deletion_count as usize == rg_rows {
                    // all rows already deleted, active_rows = 0
                    continue;
                }

                // Zone map pruning
                if rg_i < footer.zone_maps.len() {
                    if let Some(zm) = footer.zone_maps[rg_i]
                        .iter()
                        .find(|z| z.col_idx as usize == col_idx)
                    {
                        let skip = if zm.is_float {
                            !zm.may_overlap_float_range(low, high)
                        } else {
                            !zm.may_overlap_int_range(low_i, high_i)
                        };
                        if skip {
                            new_total_active += rg_meta.active_rows() as u64;
                            continue;
                        }
                    }
                }

                let rg_end = (rg_meta.offset + rg_meta.data_size) as usize;
                if rg_end > mmap_ref.len() {
                    can_fast_delete = false;
                    break 'rg_loop;
                }

                // Compressed RGs cannot be in-place updated — fall back
                if mmap_ref.len() >= rg_meta.offset as usize + 29
                    && mmap_ref[rg_meta.offset as usize + 28] != RG_COMPRESS_NONE
                {
                    can_fast_delete = false;
                    break 'rg_loop;
                }

                let body = &mmap_ref[(rg_meta.offset as usize + 32)..rg_end];
                let id_encoding = mmap_ref
                    .get(rg_meta.offset as usize + 30)
                    .copied()
                    .unwrap_or(RG_IDS_PLAIN);
                let id_section = rg_id_section_len(rg_rows, id_encoding);
                if id_section + del_vec_len > body.len() {
                    can_fast_delete = false;
                    break 'rg_loop;
                }

                // Require RCIX col_offsets — without them we can't find the target column
                let rcix_ok =
                    rg_i < footer.col_offsets.len() && col_idx < footer.col_offsets[rg_i].len();
                if !rcix_ok {
                    can_fast_delete = false;
                    break 'rg_loop;
                }

                let encoding_version = if mmap_ref.len() > rg_meta.offset as usize + 29 {
                    mmap_ref[rg_meta.offset as usize + 29]
                } else {
                    0
                };

                let col_body_off = footer.col_offsets[rg_i][col_idx] as usize;
                if col_body_off + null_bitmap_len > body.len() {
                    can_fast_delete = false;
                    break 'rg_loop;
                }
                let null_bytes = &body[col_body_off..col_body_off + null_bitmap_len];
                let data_start = col_body_off + null_bitmap_len;
                let col_bytes = &body[data_start..];
                let enc_offset = if rg_columns_are_encoded(encoding_version) { 1 } else { 0 };
                let encoding = if rg_columns_are_encoded(encoding_version) && !col_bytes.is_empty() {
                    col_bytes[0]
                } else {
                    COL_ENCODING_PLAIN
                };

                // Handle PLAIN and RLE encodings — fall back for others
                if col_bytes.len() <= enc_offset + 8 {
                    can_fast_delete = false;
                    break 'rg_loop;
                }

                let del_bytes_src = &body[id_section..id_section + del_vec_len];
                let mut del_bytes = del_bytes_src.to_vec();
                let has_deletes = rg_meta.deletion_count > 0;
                let mut rg_newly_deleted: i64 = 0;

                // Decode column data based on encoding
                let payload: Vec<u8> = if encoding == COL_ENCODING_RLE {
                    // RLE format: [count:u64][num_runs:u64][(value:i64, run_len:u32)...]
                    let rle_data = &col_bytes[enc_offset..];
                    if rle_data.len() < 16 {
                        can_fast_delete = false;
                        break 'rg_loop;
                    }
                    let count = u64::from_le_bytes(rle_data[0..8].try_into().unwrap()) as usize;
                    let num_runs = u64::from_le_bytes(rle_data[8..16].try_into().unwrap()) as usize;
                    // `num_runs * 12` wraps for a corrupt header, and the wrapped
                    // value can satisfy a plain `<` check while the loop below then
                    // slices past the end of `rle_data` (an "end index N out of
                    // range" panic). Require the exact byte count with checked
                    // arithmetic.
                    let Some(needed) = num_runs.checked_mul(12).and_then(|n| n.checked_add(16)) else {
                        can_fast_delete = false;
                        break 'rg_loop;
                    };
                    if rle_data.len() < needed {
                        can_fast_delete = false;
                        break 'rg_loop;
                    }
                    // Decode RLE to the same payload shape as PLAIN: [count:u64][values...].
                    // The delete scanner below expects the first 8 bytes to be the value count.
                    let mut decoded = Vec::with_capacity(8 + count * 8);
                    decoded.extend_from_slice(&(count as u64).to_le_bytes());
                    let mut pos = 16;
                    for _ in 0..num_runs {
                        let val = i64::from_le_bytes(rle_data[pos..pos + 8].try_into().unwrap());
                        pos += 8;
                        let run_len =
                            u32::from_le_bytes(rle_data[pos..pos + 4].try_into().unwrap()) as usize;
                        pos += 4;
                        for _ in 0..run_len {
                            decoded.extend_from_slice(&val.to_le_bytes());
                        }
                    }
                    decoded
                } else if encoding == COL_ENCODING_PLAIN {
                    col_bytes[enc_offset..].to_vec()
                } else {
                    can_fast_delete = false;
                    break 'rg_loop;
                };

                let count = u64::from_le_bytes(payload[0..8].try_into().unwrap()) as usize;
                let n = count
                    .min(rg_rows)
                    .min((payload.len().saturating_sub(8)) / 8);
                let vals_raw = &payload[8..];
                if is_int {
                    for i in 0..n {
                        if has_deletes && (del_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                            continue;
                        }
                        if (null_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                            continue;
                        }
                        let v =
                            i64::from_le_bytes(vals_raw[i * 8..(i + 1) * 8].try_into().unwrap());
                        if v >= low_i && v <= high_i {
                            del_bytes[i / 8] |= 1 << (i % 8);
                            rg_newly_deleted += 1;
                        }
                    }
                } else {
                    for i in 0..n {
                        if has_deletes && (del_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                            continue;
                        }
                        if (null_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                            continue;
                        }
                        let v =
                            f64::from_le_bytes(vals_raw[i * 8..(i + 1) * 8].try_into().unwrap());
                        if v >= low && v <= high {
                            del_bytes[i / 8] |= 1 << (i % 8);
                            rg_newly_deleted += 1;
                        }
                    }
                }

                newly_deleted += rg_newly_deleted;
                let new_del_count = if rg_newly_deleted > 0 {
                    del_bytes.iter().map(|b| b.count_ones()).sum::<u32>()
                } else {
                    rg_meta.deletion_count
                };
                new_total_active += (rg_rows as u32 - new_del_count) as u64;

                // Only enqueue a write if this RG actually had new deletions
                if rg_newly_deleted > 0 {
                    // The ID section is empty for contiguous row groups, so the
                    // deletion vector starts right after the body header.
                    let del_vec_offset = rg_meta.offset + 32 + id_section as u64;
                    rg_writes.push((
                        rg_i,
                        RgWrite {
                            del_vec_offset,
                            del_bytes,
                            new_del_count,
                        },
                    ));

                    // Zone map staleness fix: if deleted values touched the zone map boundary,
                    // rescan remaining active rows so future queries can prune this RG.
                    if rg_i < footer.zone_maps.len() {
                        if let Some(zm_pos) = footer.zone_maps[rg_i]
                            .iter()
                            .position(|z| z.col_idx as usize == col_idx)
                        {
                            let zm = &footer.zone_maps[rg_i][zm_pos];
                            let boundary_hit = if zm.is_float {
                                low <= f64::from_bits(zm.max_bits as u64)
                                    && high >= f64::from_bits(zm.min_bits as u64)
                            } else {
                                low_i <= zm.max_bits && high_i >= zm.min_bits
                            };
                            if boundary_hit {
                                let updated_del = &rg_writes.last().unwrap().1.del_bytes;
                                let mut new_min = i64::MAX;
                                let mut new_max = i64::MIN;
                                let n_scan = count.min(rg_rows).min(vals_raw.len() / 8);
                                if is_int {
                                    for i in 0..n_scan {
                                        if (updated_del[i / 8] >> (i % 8)) & 1 == 1 {
                                            continue;
                                        }
                                        if (null_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                                            continue;
                                        }
                                        let v = i64::from_le_bytes(
                                            vals_raw[i * 8..(i + 1) * 8].try_into().unwrap(),
                                        );
                                        if v < new_min {
                                            new_min = v;
                                        }
                                        if v > new_max {
                                            new_max = v;
                                        }
                                    }
                                } else {
                                    for i in 0..n_scan {
                                        if (updated_del[i / 8] >> (i % 8)) & 1 == 1 {
                                            continue;
                                        }
                                        if (null_bytes[i / 8] >> (i % 8)) & 1 == 1 {
                                            continue;
                                        }
                                        let v = f64::from_le_bytes(
                                            vals_raw[i * 8..(i + 1) * 8].try_into().unwrap(),
                                        );
                                        let v_bits = v.to_bits() as i64;
                                        if v_bits < new_min {
                                            new_min = v_bits;
                                        }
                                        if v_bits > new_max {
                                            new_max = v_bits;
                                        }
                                    }
                                }
                                // new_min > new_max means all rows deleted — use impossible range
                                zm_updates.push(ZmUpdate {
                                    rg_i,
                                    zm_pos,
                                    new_min: if new_min <= new_max { new_min } else { 1 },
                                    new_max: if new_min <= new_max { new_max } else { 0 },
                                });
                            }
                        }
                    }
                }
            }
        }

        if !can_fast_delete {
            return Ok(None);
        }
        if newly_deleted == 0 {
            return Ok(Some(0));
        }

        // Apply zone map updates (stale boundary fix) so future scans can prune these RGs
        for zu in zm_updates {
            if zu.rg_i < footer.zone_maps.len() && zu.zm_pos < footer.zone_maps[zu.rg_i].len() {
                footer.zone_maps[zu.rg_i][zu.zm_pos].min_bits = zu.new_min;
                footer.zone_maps[zu.rg_i][zu.zm_pos].max_bits = zu.new_max;
            }
        }

        // Reuse the already-parsed footer (no re-read from disk needed)
        let mut footer_mut = footer;

        // On Unix: defer all disk writes to global pending map (zero I/O at DELETE time).
        // The next open_with_durability / open_for_read_with_file call applies pending state.
        #[cfg(unix)]
        {
            // Only the header, the deletion-vector pages and the footer can be
            // stale for point reads; keep the remaining cached pages.
            let mut affected: Vec<(u64, u64)> = vec![(0, 1), (footer_offset, u64::MAX)];
            for (rg_i, wr) in &rg_writes {
                let del_vec_len = (footer_mut.row_groups[*rg_i].row_count as usize + 7) / 8;
                affected.push((wr.del_vec_offset, wr.del_vec_offset + del_vec_len as u64));
            }
            self.invalidate_page_ranges(&affected);
            self.invalidate_derived_read_caches();

            // Update footer deletion counts
            for (rg_i, wr) in &rg_writes {
                footer_mut.row_groups[*rg_i].deletion_count = wr.new_del_count;
            }

            // Serialize pending state to global map (no file I/O)
            let footer_bytes = footer_mut.to_bytes();
            let mut buf = Vec::with_capacity(36 + rg_writes.len() * 20 + 12 + footer_bytes.len());
            buf.extend_from_slice(b"APXP");
            // Record the file identity so the deferred state is only applied to
            // the same file incarnation. A table recreated at the same path
            // (drop_if_exists, external temp-dir cleanup) must not receive the
            // old deletion vectors.
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::metadata(&self.path)
                .map(|m| (m.dev(), m.ino()))
                .unwrap_or((0, 0));
            buf.extend_from_slice(&meta.0.to_le_bytes());
            buf.extend_from_slice(&meta.1.to_le_bytes());
            // Also record the file length and mtime the snapshot describes. If
            // either changed by the time the state is applied, another writer
            // published a newer base file and this snapshot's footer must not be
            // written back (see `apply_pending_deletes`).
            let snapshot = std::fs::metadata(&self.path)
                .map(|m| {
                    (
                        m.len(),
                        m.modified()
                            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
                            .duration_since(std::time::SystemTime::UNIX_EPOCH)
                            .map(|since| since.as_nanos() as u64)
                            .unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            buf.extend_from_slice(&snapshot.0.to_le_bytes());
            buf.extend_from_slice(&snapshot.1.to_le_bytes());
            buf.extend_from_slice(&(rg_writes.len() as u32).to_le_bytes());
            for (rg_i, wr) in &rg_writes {
                let del_vec_len = (footer_mut.row_groups[*rg_i].row_count as usize + 7) / 8;
                buf.extend_from_slice(&(*rg_i as u32).to_le_bytes());
                buf.extend_from_slice(&wr.del_vec_offset.to_le_bytes());
                buf.extend_from_slice(&(del_vec_len as u32).to_le_bytes());
                buf.extend_from_slice(&wr.del_bytes[..del_vec_len]);
            }
            buf.extend_from_slice(&footer_offset.to_le_bytes());
            buf.extend_from_slice(&(footer_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&footer_bytes);

            // Store in global map — zero file I/O at DELETE time
            global_pending_deletes()
                .write()
                .unwrap()
                .as_mut()
                .map(|m| m.insert(self.path.clone(), buf));

            // Update header in memory only (not on disk)
            self.header.write().row_count = new_total_active;
        }
        #[cfg(not(unix))]
        {
            // Non-Unix: full mmap invalidation + seek-based writes.
            // On Windows, invalidate engine cache first to release mmap handles
            // that would otherwise block file writes (OS error 1224).
            self.mmap_cache.write().invalidate();
            let mut affected: Vec<(u64, u64)> = vec![(0, 1), (footer_offset, u64::MAX)];
            for (rg_i, wr) in &rg_writes {
                let del_vec_len = (footer_mut.row_groups[*rg_i].row_count as usize + 7) / 8;
                affected.push((wr.del_vec_offset, wr.del_vec_offset + del_vec_len as u64));
            }
            self.invalidate_page_ranges(&affected);
            self.invalidate_derived_read_caches();
            *self.file.write() = None;
            *self.write_file.write() = None;
            #[cfg(windows)]
            super::engine::engine().invalidate(&self.path);
            crate::storage::epoch::bump(&self.path);

            let mut file_mut = OpenOptions::new().read(true).write(true).open(&self.path)?;
            for (rg_i, wr) in &rg_writes {
                file_mut.seek(SeekFrom::Start(wr.del_vec_offset))?;
                let rg_rows = footer_mut.row_groups[*rg_i].row_count as usize;
                let del_vec_len = (rg_rows + 7) / 8;
                file_mut.write_all(&wr.del_bytes[..del_vec_len])?;
                footer_mut.row_groups[*rg_i].deletion_count = wr.new_del_count;
            }
            file_mut.seek(SeekFrom::Start(footer_offset))?;
            let new_footer_bytes = footer_mut.to_bytes();
            file_mut.write_all(&new_footer_bytes)?;
            // Footer size is identical for deletion-only ops; skip set_len on Windows
            // to avoid an unnecessary syscall (deletion counts change but entry count doesn't).
            #[cfg(not(windows))]
            {
                let new_end = footer_offset + new_footer_bytes.len() as u64;
                file_mut.set_len(new_end)?;
            }
            {
                let mut hdr = self.header.write();
                hdr.row_count = new_total_active;
                file_mut.seek(SeekFrom::Start(0))?;
                file_mut.write_all(&hdr.to_bytes())?;
            }
            file_mut.flush()?;
            *self.file.write() = Some(file_mut);
        }

        Ok(Some(newly_deleted))
    }

    /// Delete rows by their IDs directly from mmap — bypasses the id_to_idx HashMap.
    /// Reads each RG's ID section via mmap and uses binary search to locate target rows.
    /// Only RGs with new deletions are written back.
    /// Returns `Some(newly_deleted)` on success, `None` if fast path unavailable.
    pub fn delete_ids_inplace_v4(&self, ids: &[u64]) -> io::Result<Option<i64>> {
        if ids.is_empty() {
            return Ok(Some(0));
        }

        let header = self.header.read();
        let is_v4 = supported_file_version(header.version) && header.footer_offset > 0;
        let footer_offset = header.footer_offset;
        drop(header);
        if !is_v4 {
            return Ok(None);
        }

        let footer_opt = self.get_or_load_footer()?;
        let footer = match footer_opt {
            Some(f) => f,
            None => return Ok(None),
        };

        let mut sorted_ids = ids.to_vec();
        sorted_ids.sort_unstable();

        struct RgWrite {
            del_vec_offset: u64,
            del_bytes: Vec<u8>,
            new_del_count: u32,
        }
        let mut rg_writes: Vec<(usize, RgWrite)> = Vec::new();
        let mut newly_deleted: i64 = 0;
        let mut new_total_active: u64 = 0;

        {
            let file_guard = self.file.read();
            let file = match file_guard.as_ref() {
                Some(f) => f,
                None => return Ok(None),
            };
            let mut mmap = self.mmap_cache.write();
            let mmap_ref = match mmap.get_or_create(file) {
                Ok(m) => m,
                Err(_) => return Ok(None),
            };

            for (rg_i, rg_meta) in footer.row_groups.iter().enumerate() {
                let rg_rows = rg_meta.row_count as usize;
                if rg_rows == 0 {
                    continue;
                }
                if rg_meta.deletion_count as usize == rg_rows {
                    continue;
                }

                let rg_end = (rg_meta.offset + rg_meta.data_size) as usize;
                if rg_end > mmap_ref.len() {
                    return Ok(None);
                }
                if mmap_ref.len() >= rg_meta.offset as usize + 29
                    && mmap_ref[rg_meta.offset as usize + 28] != RG_COMPRESS_NONE
                {
                    return Ok(None);
                }

                let body_start = rg_meta.offset as usize + 32;
                let id_encoding = mmap_ref
                    .get(rg_meta.offset as usize + 30)
                    .copied()
                    .unwrap_or(RG_IDS_PLAIN);
                let ids_size = rg_id_section_len(rg_rows, id_encoding);
                let del_vec_len = (rg_rows + 7) / 8;
                if body_start + ids_size + del_vec_len > rg_end {
                    return Ok(None);
                }

                let rg_ids_cow = (id_encoding == RG_IDS_PLAIN).then(|| {
                    bytes_as_u64_slice(&mmap_ref[body_start..body_start + ids_size], rg_rows)
                });

                // Quick range check (IDs are monotonically increasing within each RG)
                let lo = sorted_ids.partition_point(|&x| x < rg_meta.min_id);
                let hi = sorted_ids.partition_point(|&x| x <= rg_meta.max_id);
                if lo >= hi {
                    new_total_active += rg_meta.active_rows() as u64;
                    continue;
                }

                let del_bytes_src =
                    &mmap_ref[body_start + ids_size..body_start + ids_size + del_vec_len];
                let mut del_bytes = del_bytes_src.to_vec();
                let mut rg_newly_deleted: i64 = 0;

                for &target_id in &sorted_ids[lo..hi] {
                    let pos = if id_encoding == RG_IDS_IMPLICIT_CONTIGUOUS {
                        target_id
                            .checked_sub(rg_meta.min_id)
                            .and_then(|offset| (offset < rg_rows as u64).then_some(offset as usize))
                    } else {
                        rg_ids_cow
                            .as_deref()
                            .and_then(|rg_ids| rg_ids.binary_search(&target_id).ok())
                    };
                    if let Some(pos) = pos {
                        if (del_bytes[pos / 8] >> (pos % 8)) & 1 == 0 {
                            del_bytes[pos / 8] |= 1 << (pos % 8);
                            rg_newly_deleted += 1;
                        }
                    }
                }

                newly_deleted += rg_newly_deleted;
                let new_del_count = if rg_newly_deleted > 0 {
                    del_bytes.iter().map(|b| b.count_ones()).sum::<u32>()
                } else {
                    rg_meta.deletion_count
                };
                new_total_active += (rg_rows as u32 - new_del_count) as u64;

                if rg_newly_deleted > 0 {
                    let del_vec_offset = rg_meta.offset + 32 + ids_size as u64;
                    rg_writes.push((
                        rg_i,
                        RgWrite {
                            del_vec_offset,
                            del_bytes,
                            new_del_count,
                        },
                    ));
                }
            }
        }

        if newly_deleted == 0 {
            return Ok(Some(0));
        }

        let mut footer_mut = footer;
        self.mmap_cache.write().invalidate();
        self.invalidate_page_cache();
        *self.file.write() = None;
        *self.write_file.write() = None;
        #[cfg(windows)]
        super::engine::engine().invalidate(&self.path);
        crate::storage::epoch::bump(&self.path);

        let mut file = OpenOptions::new().write(true).open(&self.path)?;

        for (rg_i, wr) in &rg_writes {
            file.seek(SeekFrom::Start(wr.del_vec_offset))?;
            let del_vec_len = (footer_mut.row_groups[*rg_i].row_count as usize + 7) / 8;
            file.write_all(&wr.del_bytes[..del_vec_len])?;
            footer_mut.row_groups[*rg_i].deletion_count = wr.new_del_count;
        }

        file.seek(SeekFrom::Start(footer_offset))?;
        let new_footer_bytes = footer_mut.to_bytes();
        file.write_all(&new_footer_bytes)?;
        // Footer size is identical (deletion counts only); skip set_len on Windows.
        let new_end = footer_offset + new_footer_bytes.len() as u64;
        #[cfg(not(target_os = "windows"))]
        file.set_len(new_end)?;
        file.flush()?;

        {
            let mut hdr = self.header.write();
            hdr.row_count = new_total_active;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&hdr.to_bytes())?
        }
        file.flush()?;
        drop(file);

        *self.file.write() = Some(open_for_sequential_read(&self.path)?);
        Ok(Some(newly_deleted))
    }

    /// Write a new Row Group to disk without modifying in-memory state.
    /// Called by save() when rows are already in memory and only need persisting.
    /// Also called by append_row_group() which additionally updates memory.
    fn write_row_group_to_disk(
        &self,
        new_ids: &[u64],
        new_columns: &[ColumnData],
        new_nulls: &[Vec<u8>],
        pending_delete_start: Option<usize>,
    ) -> io::Result<()> {
        // An append rewrites the header and the footer in place, so it is a
        // base-file mutation like a full rewrite and shares the per-table lock.
        // Concurrently applying deferred deletes (which also writes the footer
        // and the header) used to interleave with it and publish the older
        // footer — resurrecting deleted rows and orphaning the new Row Group.
        let _rewrite_guard = crate::storage::table_save_lock::rewrite_lock(&self.path);
        // A large append keeps the whole-table statistics usable by merging the
        // new batch into the sidecar it drops below; the merged file is written
        // only after the new header is published. Small appends stay drop-only
        // (the sidecar is rebuilt by the first scalar aggregate that needs it).
        let sidecar_to_merge = if new_ids.len() >= Self::STATS_MERGE_MIN_ROWS {
            self.try_read_col_stats_sidecar()
        } else {
            None
        };
        let header = self.header.read();
        if !supported_file_version(header.version) || header.footer_offset == 0 {
            return Err(err_data("write_row_group_to_disk requires V4 format file"));
        }
        let footer_offset = header.footer_offset;
        let header_rg_size = (header.row_group_size as usize).max(1024);
        // Compressed appends follow the same granularity cap as a full rewrite;
        // a header written before that cap must not reintroduce whole-group
        // decode costs on the new row groups.
        let rg_size = if matches!(self.compression(), CompressionType::None) {
            header_rg_size
        } else {
            header_rg_size.min(Self::COMPRESSED_ROW_GROUP_SIZE as usize)
        };
        drop(header);

        // Read existing footer
        let file_len = std::fs::metadata(&self.path)?.len();
        let footer_bytes = {
            let file_guard = self.file.read();
            let file = file_guard
                .as_ref()
                .ok_or_else(|| err_not_conn("File not open"))?;
            let mut mmap = self.mmap_cache.write();
            let size = (file_len - footer_offset) as usize;
            let mut buf = vec![0u8; size];
            mmap.read_at(file, &mut buf, footer_offset)?;
            buf
        };
        let mut footer = V4Footer::from_bytes(&footer_bytes)?;

        // Schema evolution: merge any new columns from in-memory schema into footer
        {
            let mem_schema = self.schema.read();
            for (name, ct) in &mem_schema.columns {
                if footer.schema.get_index(name).is_none() {
                    footer.schema.add_column(name, *ct);
                }
            }
        }
        let col_count = footer.schema.column_count();

        // Release mmap before writing. An append overwrites the header and
        // everything from the old footer onwards; every earlier data page stays
        // byte-identical, so its cached pages remain valid.
        self.mmap_cache.write().invalidate();
        self.invalidate_page_ranges(&[(0, 1), (footer_offset, u64::MAX)]);
        self.invalidate_derived_read_caches();
        *self.file.write() = None;
        *self.write_file.write() = None;
        crate::storage::epoch::bump(&self.path);
        self.delete_col_stats_sidecar()?;

        // Open file for append — seek to old footer position (overwrite it)
        let mut file = OpenOptions::new().write(true).open(&self.path)?;
        file.seek(SeekFrom::Start(footer_offset))?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);

        // Chunk the batch into Row Groups of `row_group_size` so single large
        // appends never produce oversized RGs (bounds per-RG memory for later
        // streaming compaction and keeps zone-map granularity).
        let mut chunk_start = 0usize;
        while chunk_start < new_ids.len() || (new_ids.is_empty() && footer.row_groups.is_empty()) {
            let chunk_end = if new_ids.is_empty() {
                0
            } else {
                (chunk_start + rg_size).min(new_ids.len())
            };
            let rg_rows = chunk_end - chunk_start;
            let rg_offset = writer.stream_position()?;
            let chunk_ids = &new_ids[chunk_start..chunk_end];
            let min_id = chunk_ids.iter().copied().min().unwrap_or(0);
            let max_id = chunk_ids.iter().copied().max().unwrap_or(0);
            let id_encoding =
                rg_id_encoding_for(chunk_ids, implicit_ids_allowed(&self.path));
            let id_section_len = rg_id_section_len(rg_rows, id_encoding);
            let encoding_options = self.column_encoding_options();

            // Serialize RG body to buffer (IDs + deletion vector + columns)
            let null_bitmap_len = (rg_rows + 7) / 8;
            let (delete_bitmap, deletion_count) = if let Some(start_row) = pending_delete_start {
                let deleted = self.deleted.read();
                let mut bitmap = vec![0u8; null_bitmap_len];
                let mut count = 0u32;
                for row_idx in 0..rg_rows {
                    let source_row = start_row + chunk_start + row_idx;
                    let source_byte = source_row / 8;
                    let source_bit = source_row % 8;
                    if source_byte < deleted.len()
                        && (deleted[source_byte] >> source_bit) & 1 == 1
                    {
                        bitmap[row_idx / 8] |= 1 << (row_idx % 8);
                        count += 1;
                    }
                }
                (bitmap, count)
            } else {
                // append_row_group() receives brand-new rows that are not present in
                // this backend's in-memory deleted bitmap. Reusing old tombstones
                // here would make new rows invisible and corrupt active row counts.
                (vec![0u8; null_bitmap_len], 0)
            };
            let mut body_buf: Vec<u8> = Vec::with_capacity(id_section_len + rg_rows * col_count);
            let mut col_ends: Vec<usize> = Vec::with_capacity(col_count);
            let mut col_ranges: Vec<(usize, usize)> = Vec::with_capacity(col_count);
            {
                let mut body_writer = std::io::Cursor::new(&mut body_buf);

                if id_encoding == RG_IDS_PLAIN {
                    for &id in chunk_ids {
                        body_writer.write_all(&id.to_le_bytes())?;
                    }
                }

                // Deletion vector for rows that were inserted and deleted before flush.
                body_writer.write_all(&delete_bitmap)?;

                // Columns
                let mut new_rg_col_offsets: Vec<u32> = Vec::with_capacity(col_count);
                for col_idx in 0..col_count {
                    // Record body offset of this column's null bitmap for RCIX
                    new_rg_col_offsets.push(body_writer.position() as u32);

                    // Null bitmap (chunk slice)
                    let col_nulls = new_nulls.get(col_idx).map(|v| v.as_slice()).unwrap_or(&[]);
                    let chunk_nulls = Self::slice_null_bitmap(col_nulls, chunk_start, chunk_end);
                    let padded = if chunk_nulls.len() < null_bitmap_len {
                        let mut v = vec![0u8; null_bitmap_len];
                        let copy = chunk_nulls.len().min(null_bitmap_len);
                        v[..copy].copy_from_slice(&chunk_nulls[..copy]);
                        v
                    } else {
                        chunk_nulls
                    };
                    body_writer.write_all(&padded)?;

                    // Column data — dict-encode if footer schema expects StringDict
                    if col_idx < new_columns.len() {
                        let col_full = &new_columns[col_idx];
                        let col = if chunk_start == 0 && chunk_end == col_full.len() {
                            col_full
                        } else {
                            &col_full.slice_range(chunk_start, chunk_end)
                        };
                        let col_type = if col_idx < footer.schema.columns.len() {
                            footer.schema.columns[col_idx].1
                        } else {
                            ColumnType::Int64
                        };
                        if col_type == ColumnType::StringDict
                            && matches!(col, ColumnData::String { .. })
                        {
                            if let Some(dict) = col.to_dict_encoded() {
                                write_column_encoded(&dict, col_type, &mut body_writer, encoding_options)?;
                            } else {
                                write_column_encoded(col, col_type, &mut body_writer, encoding_options)?;
                            }
                        } else {
                            write_column_encoded(col, col_type, &mut body_writer, encoding_options)?;
                        }
                    }
                    col_ends.push(body_writer.position() as usize);
                }
                for idx in 0..col_count {
                    col_ranges.push((new_rg_col_offsets[idx] as usize, col_ends[idx]));
                }

                // The ZMAP section is positional per Row Group, so the section
                // has to be padded up to this group's index before ours can be
                // appended. Earlier groups that were written before this
                // metadata existed keep an empty slot and simply stay unprunable
                // instead of shifting every later group's maps by one.
                while footer.zone_maps.len() < footer.row_groups.len() {
                    footer.zone_maps.push(Vec::new());
                }
                footer.zone_maps.push(compute_rg_zone_maps(
                    &new_columns,
                    new_nulls,
                    chunk_start,
                    chunk_end,
                ));
            }

            let layout = table_uses_chunk_layout(&footer.chunk_tables);
            let (compress_flag, disk_body, body_chunks, new_rg_col_offsets) =
                encode_rg_body_with_layout(body_buf, &col_ranges, self.compression(), layout)?;
            footer.col_offsets.push(new_rg_col_offsets);
            let encoding_version = if body_chunks.is_some() {
                RG_CHUNKED_ENCODING_VERSION
            } else {
                RG_ENCODING_VERSION
            };
            {
                let chunk_tables = std::sync::Arc::make_mut(&mut footer.chunk_tables);
                while chunk_tables.len() < footer.row_groups.len() {
                    chunk_tables.push(Vec::new());
                }
                chunk_tables.push(match body_chunks {
                    Some(cols) => cols.into_iter().map(Some).collect(),
                    None => Vec::new(),
                });
            }

            // Write RG header (32 bytes) — byte 28 = compression flag
            writer.write_all(MAGIC_ROW_GROUP)?;
            writer.write_all(&(rg_rows as u32).to_le_bytes())?;
            writer.write_all(&(col_count as u32).to_le_bytes())?;
            writer.write_all(&min_id.to_le_bytes())?;
            writer.write_all(&max_id.to_le_bytes())?;
            writer.write_all(&[compress_flag, encoding_version, id_encoding, 0])?;

            // RG body (possibly compressed)
            writer.write_all(&disk_body)?;

            // Update footer with new RG
            footer.row_groups.push(RowGroupMeta {
                offset: rg_offset,
                data_size: writer.stream_position()? - rg_offset,
                row_count: rg_rows as u32,
                min_id,
                max_id,
                deletion_count,
            });

            if new_ids.is_empty() {
                break;
            }
            chunk_start = chunk_end;
        }

        let rg_end = writer.stream_position()?;
        let active_rows_after: u64 = footer
            .row_groups
            .iter()
            .map(|rg| (rg.row_count as u64).saturating_sub(rg.deletion_count as u64))
            .sum();

        // Write updated footer + trailer (footer_size + magic)
        let new_footer_offset = rg_end;
        let footer_bytes = footer.to_bytes();
        writer.write_all(&footer_bytes)?;
        writer.write_all(&(footer_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(MAGIC_V4_FOOTER)?;
        writer.flush()?;

        // Fix header
        let new_persisted =
            self.persisted_row_count.load(Ordering::SeqCst) + new_ids.len() as u64;
        let writer_inner = writer.get_mut();
        {
            let mut header = self.header.write();
            header.version = self.format_version_for(&footer.chunk_tables);
            header.row_count = active_rows_after;
            header.footer_offset = new_footer_offset;
            header.row_group_count = footer.row_groups.len() as u32;
        }
        self.cached_footer_offset
            .store(new_footer_offset, Ordering::Release);
        let header = self.header.read();
        writer_inner.seek(SeekFrom::Start(0))?;
        writer_inner.write_all(&header.to_bytes())?;
        writer_inner.flush()?;

        drop(header);
        drop(writer);

        // Reopen file
        let new_file = open_for_sequential_read(&self.path)?;
        *self.file.write() = Some(new_file);

        if self.durability == super::DurabilityLevel::Fast {
            self.mark_main_sync_pending();
        } else {
            self.sync_main_file_data()?;
            self.clear_main_sync_pending();
        }

        // Update persisted count (disk now has more rows)
        self.persisted_row_count
            .store(new_persisted, Ordering::SeqCst);

        // Republish the column statistics now that the header describes the new
        // rows: the sidecar was deleted above, so the merged file always matches
        // the committed row count.
        if let Some(existing) = sidecar_to_merge {
            self.merge_col_stats_sidecar(existing, &footer.schema, new_columns, new_nulls);
        }

        // Keep this storage instance coherent when it stays warm in the insert cache.
        // Without this, a cached V4 footer from before the append can point at the
        // overwritten old-footer bytes, and later readers/deleters may interpret row data
        // as row-group metadata.
        *self.v4_footer.write() = Some(footer);

        Ok(())
    }

    /// Append a new Row Group to an existing V4 file without rewriting.
    /// Overwrites old footer, writes new RG + updated footer, fixes header.
    /// Also publishes the new ID range, active count and next ID.
    /// Use this when adding NEW data that is NOT already in memory.
    pub fn append_row_group(
        &self,
        new_ids: &[u64],
        new_columns: &[ColumnData],
        new_nulls: &[Vec<u8>],
    ) -> io::Result<()> {
        let rg_rows = new_ids.len();
        self.write_row_group_to_disk(new_ids, new_columns, new_nulls, None)?;

        // Deliberately do NOT extend `ids` here. These rows are persisted, and
        // `ids` / `columns` / `nulls` are the *pending* buffer — a parallel trio
        // that must stay the same length. Appending to `ids` alone left the trio
        // ragged, so the next in-memory insert recorded its null bit at an
        // absolute index while its column data sat at a relative one, and the
        // following flush sliced the wrong bytes out of both.
        let next_id = new_ids
            .iter()
            .max()
            .map(|&id| id + 1)
            .unwrap_or(crate::storage::FIRST_ROW_ID);
        let current_next = self.next_id.load(Ordering::SeqCst);
        if next_id > current_next {
            self.next_id.store(next_id, Ordering::SeqCst);
        }
        self.active_count
            .fetch_add(rg_rows as u64, Ordering::SeqCst);
        *self.id_to_idx.write() = None;

        Ok(())
    }

    /// Explicitly sync data to disk (fsync)
    ///
    /// This ensures all buffered data is written to persistent storage.
    /// For safe/max durability modes, also syncs the WAL file.
    /// Called automatically for Safe/Max durability levels on save().
    /// For Fast durability, call this manually when you need durability guarantees.
    fn sync_open_file_data(file: &File) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        {
            let rc = unsafe { libc::fsync(file.as_raw_fd()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            };
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            file.sync_data()
        }
        #[cfg(not(unix))]
        {
            file.sync_all()
        }
    }

    fn sync_path_data(path: &Path) -> io::Result<()> {
        let file = OpenOptions::new().write(true).append(true).open(path)?;
        Self::sync_open_file_data(&file)
    }

    fn sync_main_file_data(&self) -> io::Result<()> {
        #[cfg(unix)]
        {
            let file_guard = self.file.read();
            if let Some(file) = file_guard.as_ref() {
                return Self::sync_open_file_data(file);
            }
        }

        Self::sync_path_data(&self.path)
    }

    fn sync_delta_file_data(&self, delta_path: &Path) -> io::Result<()> {
        #[cfg(unix)]
        {
            let file_guard = self.delta_file.read();
            if let Some(file) = file_guard.as_ref() {
                return Self::sync_open_file_data(file);
            }
        }

        Self::sync_path_data(delta_path)
    }

    pub fn sync(&self) -> io::Result<()> {
        // Sync WAL first (for safe/max modes)
        if self.durability != super::DurabilityLevel::Fast {
            let mut wal_writer = self.wal_writer.write();
            if let Some(writer) = wal_writer.as_mut() {
                writer.sync()?;
            }
        }

        if self.main_sync_pending() {
            if self.path.exists() {
                self.sync_main_file_data()?;
            }
            self.clear_main_sync_pending();
        }

        let delta_path = Self::delta_path(&self.path);
        if self.delta_sync_pending() {
            if delta_path.exists() {
                self.sync_delta_file_data(&delta_path)?;
            }
            self.clear_delta_sync_pending();
        }

        let deltastore_path = {
            let mut path = self.path.clone();
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            path.set_file_name(format!("{}.deltastore", name));
            path
        };
        if self.deltastore_sync_pending() {
            if deltastore_path.exists() {
                Self::sync_path_data(&deltastore_path)?;
            }
            self.clear_deltastore_sync_pending();
        }
        Ok(())
    }

    fn stats_sidecar_path(&self) -> PathBuf {
        PathBuf::from(format!("{}.stats", self.path.display()))
    }

    /// Row-group size for a compressed table.
    ///
    /// A compressed row group carries no RCIX, so a reader has to decode the
    /// whole group before it can look at one column of one row: `LIMIT` and
    /// point reads pay for every row and column in the group (measured at
    /// 10–19x the plain twin in the round-59 record). Capping the group keeps a
    /// random touch proportional to a fixed row count while a full scan still
    /// decodes the same total bytes. The plain layout has the RCIX fast lanes
    /// and keeps the larger adaptive groups.
    const COMPRESSED_ROW_GROUP_SIZE: u32 = 4_096;

    /// Appends at or above this many rows update the column-statistics sidecar
    /// instead of dropping it. Bulk stores append in whole-batch chunks, so a
    /// large load keeps the sidecar that the aggregate fast path (and the
    /// sparse-delete correction) reads; point inserts stay drop-only because
    /// rewriting a sidecar per row would add syscalls to the insert path.
    const STATS_MERGE_MIN_ROWS: usize = 4_096;

    /// Choose the on-disk row-group size for new data.
    fn compute_adaptive_row_group_size(
        schema: &OnDemandSchema,
        columns: &[ColumnData],
        row_count: usize,
        compression: CompressionType,
    ) -> u32 {
        let adaptive = Self::adaptive_row_group_size(schema, columns, row_count);
        if matches!(compression, CompressionType::None) {
            adaptive
        } else {
            adaptive.min(Self::COMPRESSED_ROW_GROUP_SIZE)
        }
    }

    fn adaptive_row_group_size(
        schema: &OnDemandSchema,
        columns: &[ColumnData],
        row_count: usize,
    ) -> u32 {
        if row_count == 0 || schema.columns.is_empty() {
            return DEFAULT_ROW_GROUP_SIZE;
        }
        if row_count < DEFAULT_ROW_GROUP_SIZE as usize {
            return DEFAULT_ROW_GROUP_SIZE;
        }

        let sample_rows = row_count.min(2048);
        let estimated_width: f64 = schema
            .columns
            .iter()
            .enumerate()
            .map(|(col_idx, (_, col_type))| {
                Self::estimate_column_row_width(columns.get(col_idx), *col_type, sample_rows)
            })
            .sum();

        if estimated_width < 20.0 {
            131_072
        } else if estimated_width > 100.0 {
            32_768
        } else {
            DEFAULT_ROW_GROUP_SIZE
        }
    }

    fn estimate_column_row_width(
        column: Option<&ColumnData>,
        col_type: ColumnType,
        sample_rows: usize,
    ) -> f64 {
        match column {
            Some(ColumnData::Bool { .. })
            | Some(ColumnData::Int64(_))
            | Some(ColumnData::Float64(_)) => match col_type {
                ColumnType::Bool => 1.0,
                _ => 8.0,
            },
            Some(ColumnData::String { offsets, .. }) => {
                let rows = offsets.len().saturating_sub(1).min(sample_rows);
                if rows == 0 {
                    16.0
                } else {
                    let total = offsets[rows] as f64 - offsets[0] as f64;
                    4.0 + total / rows as f64
                }
            }
            Some(ColumnData::Binary { offsets, .. }) => {
                let rows = offsets.len().saturating_sub(1).min(sample_rows);
                if rows == 0 {
                    16.0
                } else {
                    let total = offsets[rows] as f64 - offsets[0] as f64;
                    4.0 + total / rows as f64
                }
            }
            Some(ColumnData::StringDict { .. }) => 4.0,
            Some(ColumnData::FixedList { dim, .. }) => (*dim as f64 * 4.0).max(8.0),
            Some(ColumnData::Float16List { dim, .. }) => (*dim as f64 * 2.0).max(4.0),
            Some(ColumnData::QuantizedList { dim, codec, .. }) => codec
                .row_width(*dim as usize)
                .map(|width| width as f64)
                .unwrap_or(16.0),
            None => match col_type {
                ColumnType::Bool => 1.0,
                ColumnType::Binary | ColumnType::String | ColumnType::StringDict | ColumnType::Json | ColumnType::List | ColumnType::Extension => 16.0,
                ColumnType::FixedList => 32.0,
                ColumnType::Float16List => 16.0,
                dtype if dtype.vector_codec().is_some() => 16.0,
                _ => 8.0,
            },
        }
    }

    /// Column statistics for `columns`, the values the sidecar stores per column.
    ///
    /// `nulls` uses the storage null bitmap convention (bit=1 means NULL) and is
    /// positional with `columns`.
    #[cold]
    #[inline(never)]
    fn column_stats_map(
        schema: &OnDemandSchema,
        columns: &[ColumnData],
        nulls: &[Vec<u8>],
    ) -> HashMap<String, (i64, f64, f64, f64, bool)> {
        // Helper: bit=1 means NULL
        #[inline]
        fn is_null_at(bm: &[u8], i: usize) -> bool {
            let b = i / 8;
            let bit = i % 8;
            b < bm.len() && (bm[b] >> bit) & 1 == 1
        }
        let mut entries: HashMap<String, (i64, f64, f64, f64, bool)> = HashMap::new();
        for (ci, (name, ctype)) in schema.columns.iter().enumerate() {
            let col = match columns.get(ci) {
                Some(c) => c,
                None => continue,
            };
            let null_bm: &[u8] = if ci < nulls.len() { &nulls[ci] } else { &[] };
            let has_nulls = !null_bm.is_empty() && null_bm.iter().any(|&b| b != 0);
            match (ctype, col) {
                (
                    ColumnType::Int64
                    | ColumnType::Int8
                    | ColumnType::Int16
                    | ColumnType::Int32
                    | ColumnType::UInt8
                    | ColumnType::UInt16
                    | ColumnType::UInt32
                    | ColumnType::UInt64
                    | ColumnType::Timestamp
                    | ColumnType::Date,
                    ColumnData::Int64(vals),
                ) if !vals.is_empty() => {
                    let (mut cnt, mut s, mut mn, mut mx) = (0i64, 0i64, i64::MAX, i64::MIN);
                    for (i, &v) in vals.iter().enumerate() {
                        if has_nulls && is_null_at(null_bm, i) {
                            continue;
                        }
                        cnt += 1;
                        s = s.wrapping_add(v);
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    if cnt > 0 {
                        entries.insert(name.clone(), (cnt, s as f64, mn as f64, mx as f64, true));
                    }
                }
                (ColumnType::Float64 | ColumnType::Float32, ColumnData::Float64(vals))
                    if !vals.is_empty() =>
                {
                    let (mut cnt, mut s, mut mn, mut mx) =
                        (0i64, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
                    for (i, &v) in vals.iter().enumerate() {
                        if has_nulls && is_null_at(null_bm, i) {
                            continue;
                        }
                        cnt += 1;
                        s += v;
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    if cnt > 0 {
                        entries.insert(name.clone(), (cnt, s, mn, mx, false));
                    }
                }
                _ => {}
            }
        }
        entries
    }

    fn write_col_stats_sidecar(&self, schema: &OnDemandSchema, columns: &[ColumnData]) {
        let nulls = self.nulls.read();
        let stats = Self::column_stats_map(schema, columns, &nulls);
        drop(nulls);
        if stats.is_empty() {
            return;
        }
        let _ = self.write_col_stats_map_sidecar(schema, &stats);
    }

    /// Merge a large append into the whole-table column-statistics sidecar.
    ///
    /// Row appends are additive, so the sidecar can be updated instead of
    /// dropped: counts and sums add, minimums/maximums widen and the integer
    /// flag survives only when both sides are integers. The caller deletes the
    /// sidecar before the new row group is published and calls this after the
    /// new header is committed, so a concurrent reader either sees no sidecar
    /// (slow but exact) or the merged one that matches the committed rows.
    ///
    /// Only large batches take this path (see [`Self::STATS_MERGE_MIN_ROWS`]):
    /// re-reading and rewriting the sidecar on every point insert would add
    /// syscalls to a path that must stay cheap.
    #[cold]
    #[inline(never)]
    fn merge_col_stats_sidecar(
        &self,
        mut existing: HashMap<String, (i64, f64, f64, f64, bool)>,
        schema: &OnDemandSchema,
        columns: &[ColumnData],
        nulls: &[Vec<u8>],
    ) {
        let incoming = Self::column_stats_map(schema, columns, nulls);
        // A column set mismatch means the sidecar cannot describe the new
        // physical rows (schema evolution or an unsupported type): stale
        // statistics are worse than none, so drop it.
        if incoming.is_empty()
            || incoming.len() != existing.len()
            || incoming.keys().any(|name| !existing.contains_key(name))
        {
            let _ = self.delete_col_stats_sidecar();
            return;
        }
        for (name, (count, sum, min, max, is_int)) in incoming {
            if let Some(entry) = existing.get_mut(&name) {
                entry.0 = entry.0.saturating_add(count);
                entry.1 += sum;
                if min < entry.2 {
                    entry.2 = min;
                }
                if max > entry.3 {
                    entry.3 = max;
                }
                entry.4 = entry.4 && is_int;
            }
        }
        let _ = self.write_col_stats_map_sidecar(schema, &existing);
    }

    pub(super) fn write_col_stats_map_sidecar(
        &self,
        schema: &OnDemandSchema,
        stats: &std::collections::HashMap<String, (i64, f64, f64, f64, bool)>,
    ) -> io::Result<()> {
        let entries: Vec<_> = schema
            .columns
            .iter()
            .filter_map(|(name, _)| stats.get(name).map(|stat| (name, stat)))
            .collect();
        let mut buf = Vec::with_capacity(12 + entries.len() * 48);
        buf.extend_from_slice(b"APEXSTAT");
        buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (name, &(count, sum, min, max, is_int)) in entries {
            let name = name.as_bytes();
            buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
            buf.extend_from_slice(name);
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&sum.to_bits().to_le_bytes());
            buf.extend_from_slice(&min.to_bits().to_le_bytes());
            buf.extend_from_slice(&max.to_bits().to_le_bytes());
            buf.push(is_int as u8);
        }
        std::fs::write(self.stats_sidecar_path(), buf)
    }

    fn delete_col_stats_sidecar(&self) -> io::Result<()> {
        let p = self.stats_sidecar_path();
        match std::fs::remove_file(&p) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err),
        }
    }
}
