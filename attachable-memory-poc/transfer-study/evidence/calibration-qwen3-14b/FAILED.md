# Preserved failed calibration attempt

The first build-only calibration attempt failed while serializing the first
completed episode: `KeyError: 'independent_instance'`. Build fixtures lack that
held-out-only metadata key. No episode receipt was written; generated responses
from that attempt are unavailable and excluded from all results. No held-out
model tasks had run. The protocol and environment receipt are retained here.

The runner now uses the build task ID as fallback metadata. This change does not
alter prompts, tools, decoding, or policy inputs. The corrected attempt has a
new source hash and lives in `calibration-v2-qwen3-14b`.
