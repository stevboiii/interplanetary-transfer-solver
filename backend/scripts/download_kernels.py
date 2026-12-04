import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIRECTORY = ROOT / "kernels"
MANIFEST = KERNEL_DIRECTORY / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    KERNEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    for kernel in manifest["kernels"]:
        destination = KERNEL_DIRECTORY / kernel["file"]
        source = (
            "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls"
            if destination.suffix == ".tls"
            else "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440.bsp"
        )

        if destination.is_file() and sha256(destination) == kernel["sha256"]:
            print(f"Verified {destination.name}")
            continue

        print(f"Downloading {destination.name}...")
        urllib.request.urlretrieve(source, destination)

        actual = sha256(destination)
        if actual != kernel["sha256"]:
            destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {destination.name}: "
                f"expected {kernel['sha256']}, got {actual}"
            )
        print(f"Verified {destination.name}")


if __name__ == "__main__":
    main()
