"""Replay image Parquet shards against the pinned FRIDA 1.8B pooling server."""
from inference import NAME, REPO, REVISION
from local_long import main

if __name__ == "__main__":
    main(REPO, REVISION, NAME, frida=True, image=True)
