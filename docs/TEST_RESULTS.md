# Test results - Jeffrey's laptop (20 December 2026)

macOS, Apple Silicon (arm64), Docker 29.9. Image `traffic-sign-app`.
UI tests ran the real `app.py` in a container with no network (`--network none`); the file uploader was simulated.

| Test | Result |
|---|---|
| Start again after restarting Docker Desktop | OK |
| Server starts without internet | OK |
| 8 test images as PNG | 8/8 correct |
| Same 8 images as JPG | 8/8 correct |
| Text file renamed to .png | Clear error message |
| Empty file | Clear error message |
| Corrupted PNG | Clear error message |
| GIF renamed to .png | Clear error message |
| File over 10 MB | Clear error message |

Known limits: a grayscale version of the Stop sign and a CMYK (print colour) JPG version were classified wrongly. Use normal colour (RGB) images.
