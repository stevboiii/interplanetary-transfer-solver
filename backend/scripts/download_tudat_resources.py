import hashlib
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESOURCE_DIRECTORY = Path.home() / ".tudat" / "resource"
MANIFEST = ROOT / "tudat_resources_manifest.json"
RESOURCE_BASE_URL = (
    "https://raw.githubusercontent.com/tudat-team/tudat-resources/"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    for resource in manifest["files"]:
        relative_path = Path(resource["file"])
        expected_hash = resource["sha256"]
        destination = RESOURCE_DIRECTORY / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and sha256(destination) == expected_hash:
            print(f"Verified {relative_path.as_posix()}")
            continue

        temporary = destination.with_suffix(destination.suffix + ".tmp")
        print(f"Downloading {relative_path.as_posix()}...")
        try:
            revision = resource.get("revision", manifest["revision"])
            urllib.request.urlretrieve(
                f"{RESOURCE_BASE_URL}{revision}/resource/"
                f"{relative_path.as_posix()}",
                temporary,
            )
            actual_hash = sha256(temporary)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"Checksum mismatch for {relative_path.as_posix()}: "
                    f"expected {expected_hash}, got {actual_hash}"
                )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Verified {relative_path.as_posix()}")


if __name__ == "__main__":
    main()
