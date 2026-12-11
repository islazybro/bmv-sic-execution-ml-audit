"""Local single-use forecast commitments. The outcome path is opened last."""
from hashlib import sha256
from pathlib import Path
import json
import os

from .data import sha


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,
                       default=str,allow_nan=False)+"\n").encode()


def digest(value):
    return sha256(value).hexdigest()


def write_exclusive(path,content):
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


class HoldoutJournal:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.path=self.folder/"holdout_journal.jsonl"
        self.commitment=self.folder/"forecast_commit.json"

    def commit(self, forecast, snapshot=None, *, snapshot_sha256=None):
        if (snapshot is None)==(snapshot_sha256 is None):
            raise ValueError("EXACTLY_ONE_SNAPSHOT_BINDING_REQUIRED")
        source_hash = sha(snapshot) if snapshot is not None else snapshot_sha256
        if len(source_hash)!=64 or any(c not in "0123456789abcdef" for c in source_hash):
            raise ValueError("INVALID_SNAPSHOT_BINDING")
        self.folder.mkdir(parents=True,exist_ok=False)
        payload={"mode":"STRICT_NO_TRADE","snapshot_sha256":source_hash,"forecast":forecast}
        body=canonical(payload)
        write_exclusive(self.commitment,body)
        event={"kind":"COMMIT","commit_sha256":digest(body),"previous":None}
        write_exclusive(self.path,canonical(event))
        return event["commit_sha256"]

    def consume(self, outcome, outcome_sha256, expected_commit):
        # Atomic exclusive claim guards concurrent readers. A crash consumes the slot.
        claim=self.folder/"holdout_open.claim"
        if claim.exists():
            raise ValueError("HOLDOUT_ALREADY_OPENED")
        log=self.path.read_bytes()
        try:
            event=json.loads(log)
        except ValueError as error:
            raise ValueError("HOLDOUT_JOURNAL_INTEGRITY") from error
        if (log!=canonical(event) or event!={"kind":"COMMIT","commit_sha256":expected_commit,"previous":None}
                or sha(self.commitment)!=expected_commit or len(outcome_sha256)!=64):
            raise ValueError("HOLDOUT_JOURNAL_INTEGRITY")
        try:
            write_exclusive(claim,canonical({"commit_sha256":expected_commit,"expected_outcome_sha256":outcome_sha256}))
        except FileExistsError as error:
            raise ValueError("HOLDOUT_ALREADY_OPENED") from error
        with self.path.open("ab") as stream:
            stream.write(canonical({"kind":"OPEN_ATTEMPT","previous":digest(log),
                                    "expected_outcome_sha256":outcome_sha256}))
            stream.flush()
            os.fsync(stream.fileno())
        data=Path(outcome).read_bytes()
        if digest(data)!=outcome_sha256:
            raise ValueError("OUTCOME_HASH_MISMATCH")
        return data
