"""Bounded-memory JSON array IO for native instruction maps."""

import hashlib
import json
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_array(path):
    """Read either legacy pretty arrays or compact arrays without loading all rows."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        buffer = ""
        cursor = 0
        eof = False

        def refill():
            nonlocal buffer, cursor, eof
            chunk = stream.read(65536)
            buffer = buffer[cursor:] + chunk
            cursor = 0
            eof = not chunk

        def skip_space():
            nonlocal cursor
            while True:
                while cursor < len(buffer) and buffer[cursor] in " \t\r\n":
                    cursor += 1
                if cursor < len(buffer) or eof:
                    return
                refill()

        skip_space()
        if cursor == len(buffer) or buffer[cursor] != "[":
            raise ValueError("instruction map must be a JSON array")
        cursor += 1
        first = True
        while True:
            skip_space()
            if cursor < len(buffer) and buffer[cursor] == "]":
                cursor += 1
                skip_space()
                if cursor != len(buffer):
                    raise ValueError("trailing instruction map data")
                return
            if not first:
                if cursor == len(buffer) or buffer[cursor] != ",":
                    raise ValueError("missing instruction separator")
                cursor += 1
                skip_space()
            while True:
                try:
                    row, end = decoder.raw_decode(buffer, cursor)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError("truncated instruction map") from None
                    refill()
            yield row
            cursor = end
            first = False


class InstructionSpool:
    """Append-only host metadata; does not change generated device instructions."""

    def __init__(self):
        self.file = tempfile.TemporaryFile(mode="w+t")
        self.count = 0
        self.pc_delta = 0

    def append(self, row):
        self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.count += 1

    def __iter__(self):
        self.file.flush()
        self.file.seek(0)
        for line in self.file:
            row = json.loads(line)
            row["pc"] += self.pc_delta
            yield row
        self.file.seek(0, 2)

    def save(self, path):
        with path.open("w") as stream:
            stream.write("[\n")
            for index, row in enumerate(self):
                if index:
                    stream.write(",\n")
                stream.write(json.dumps(row, separators=(",", ":")))
            stream.write("\n]\n")
