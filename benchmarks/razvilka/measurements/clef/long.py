"""Evaluate long on the same pinned checkpoint as this directory's short entry."""
from inference import NAME, REPO, REVISION
from local_long import main

if __name__=="__main__":
    main(REPO, REVISION, NAME, frida=False)
