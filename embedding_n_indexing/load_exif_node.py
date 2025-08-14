import datetime as _dt
from typing import Dict, Any, Optional, Tuple
from embedding_n_indexing.work_flow_state import WorkflowState
from PIL import Image, ExifTags
from langgraph.types import Command
# Optional: enable HEIC/HEIF support if pillow-heif is available.
try:
    import pillow_heif  # type: ignore
    pillow_heif.register_heif_opener()
except Exception:
    pass

from embedding_n_indexing.constants import EMBED_WHOLE_IMAGE

# Build name->tag maps for quick lookup
_TAGS_BY_NAME = {v: k for k, v in ExifTags.TAGS.items()}
_GPSTAGS_BY_ID = ExifTags.GPSTAGS  # id->name


def _rat_to_float(x) -> float:
    """Convert a PIL rational/tuple/int to float safely."""
    if x is None:
        return 0.0
    try:
        # PIL's IFDRational has numerator/denominator
        num = getattr(x, "numerator", None)
        den = getattr(x, "denominator", None)
        if num is not None and den:
            return float(num) / float(den)
        if isinstance(x, tuple) and len(x) == 2 and x[1]:
            return float(x[0]) / float(x[1])
        return float(x)
    except Exception:
        return 0.0


def _dms_to_deg(dms: Tuple[Any, Any, Any], ref: Optional[str]) -> Optional[float]:
    """Convert EXIF DMS (deg, min, sec) + ref (N/S/E/W) to signed degrees."""
    if not dms:
        return None
    try:
        d, m, s = dms
        deg = _rat_to_float(d) + _rat_to_float(m) / 60.0 + _rat_to_float(s) / 3600.0
        if ref in ("S", "W"):
            deg = -deg
        return deg
    except Exception:
        return None


def _parse_exif_datetime(value: Any) -> Optional[str]:
    """Parse EXIF DateTimeOriginal 'YYYY:MM:DD HH:MM:SS' -> ISO 8601 string."""
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii", errors="ignore")
        except Exception:
            return None
    if isinstance(value, str):
        value = value.strip()
        # Common EXIF format
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = _dt.datetime.strptime(value, fmt)
                return dt.isoformat()
            except ValueError:
                continue
        # If it doesn't parse, return raw string for traceability
        return value or None
    return None


def load_exif(state: WorkflowState) -> Command:
    """
    Extract key EXIF fields from an image file.

    Returns:
        {
          "datetime_original": str | None,  # ISO-8601 or raw string if unparsable
          "camera_make": str | None,
          "camera_model": str | None,
          "gps": {"lat": float, "lon": float, "alt": float | None} | None,
          "orientation": int | None,        # 1..8 per EXIF, None if absent
          "width": int, "height": int
        }
    """
    print("LOAD EXIF ...")
    out: Dict[str, Any] = {
        "datetime_original": None,
        "camera_make": None,
        "camera_model": None,
        "gps": None,
        "orientation": None,
        "width": None,
        "height": None,
    }

    if state["collect_exif"] :
        try:
            with Image.open(state["file_path"]) as im:
                # Always report actual pixel dimensions
                w, h = im.size
                out["width"], out["height"] = int(w), int(h)

                exif = im.getexif()  # returns an Exif object (dict-like) or empty
                if not exif:
                    return Command(
                        goto=EMBED_WHOLE_IMAGE
                    )

                # Core fields
                out["datetime_original"] = _parse_exif_datetime(
                    exif.get(_TAGS_BY_NAME.get("DateTimeOriginal"))
                )
                out["camera_make"] = exif.get(_TAGS_BY_NAME.get("Make"))
                out["camera_model"] = exif.get(_TAGS_BY_NAME.get("Model"))
                out["orientation"] = exif.get(_TAGS_BY_NAME.get("Orientation"))

                # GPS block
                gps_ifd = exif.get(_TAGS_BY_NAME.get("GPSInfo"))
                if isinstance(gps_ifd, dict) and gps_ifd:
                    # Map id->value to name->value
                    gps_named = { _GPSTAGS_BY_ID.get(k, k): v for k, v in gps_ifd.items() }

                    lat  = _dms_to_deg(gps_named.get("GPSLatitude"),  gps_named.get("GPSLatitudeRef"))
                    lon  = _dms_to_deg(gps_named.get("GPSLongitude"), gps_named.get("GPSLongitudeRef"))

                    alt = None
                    if "GPSAltitude" in gps_named:
                        alt_val = _rat_to_float(gps_named.get("GPSAltitude"))
                        ref = gps_named.get("GPSAltitudeRef")  # 0 = above, 1 = below sea level
                        if isinstance(ref, (bytes, bytearray)):
                            ref = int(ref[0]) if ref else 0
                        try:
                            ref = int(ref) if ref is not None else 0
                        except Exception:
                            ref = 0
                        alt = -alt_val if ref == 1 else alt_val

                    if lat is not None and lon is not None:
                        out["gps"] = {"lat": lat, "lon": lon, "alt": alt}

        except Exception as e:
            print(f"EXIF load error: {e}")
    
    meta = state["img_meta"]
    meta["exif"] = out
    meta["width"] = out["width"]
    meta["height"] = out["height"]
    
    return Command(
        goto=EMBED_WHOLE_IMAGE,
        update={"img_meta": meta}
    )
