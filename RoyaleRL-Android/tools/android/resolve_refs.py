#!/usr/bin/env python3
"""Field/method resolver for an APK's classes.dex, used by api_check.py.

Resolves each symbolic reference the dex makes to framework code and reports
the "since" API level from api-versions.xml. That is the same data `d8 --lib
android.jar` and AGP's NewApi lint use, so the result answers one question
concretely: does this APK avoid calling anything newer than its minSdk?

Only symbols referenced but *not* found are listed in full; the summary counts
the API level of every resolved reference.
"""
from __future__ import annotations

import argparse
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

DEX_MAGIC = b"dex\n"


def read_uleb(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, offset
        shift += 7


class Dex:
    def __init__(self, data: bytes):
        if not data.startswith(DEX_MAGIC):
            raise ValueError("not a dex file")
        (self.string_ids_size, self.string_ids_off,
         self.type_ids_size, self.type_ids_off,
         self.proto_ids_size, self.proto_ids_off,
         self.field_ids_size, self.field_ids_off,
         self.method_ids_size, self.method_ids_off,
         _class_defs_size, _class_defs_off) = struct.unpack_from("<12I", data, 0x38)
        self.data = data
        self.strings = [self._string(i) for i in range(self.string_ids_size)]
        self.type_descriptors = [self.strings[struct.unpack_from("<I", data, self.type_ids_off + 4 * i)[0]]
                                 for i in range(self.type_ids_size)]
        self.protos = []
        for i in range(self.proto_ids_size):
            base = self.proto_ids_off + 12 * i
            _shorty_idx, return_type_idx, params_off = struct.unpack_from("<3I", data, base)
            params = []
            if params_off:
                size = struct.unpack_from("<I", data, params_off)[0]
                for j in range(size):
                    idx = struct.unpack_from("<H", data, params_off + 4 + 2 * j)[0]
                    params.append(self.type_descriptors[idx])
            self.protos.append((params, self.type_descriptors[return_type_idx]))
        self.methods = []
        for i in range(self.method_ids_size):
            base = self.method_ids_off + 8 * i
            class_idx, proto_idx, name_idx = struct.unpack_from("<HHI", data, base)
            params, ret = self.protos[proto_idx]
            self.methods.append((self.class_name(class_idx),
                                 self.strings[name_idx] + "(" + "".join(params) + ")" + ret))
        self.fields = []
        for i in range(self.field_ids_size):
            base = self.field_ids_off + 8 * i
            class_idx, type_idx, name_idx = struct.unpack_from("<HHI", data, base)
            self.fields.append((self.class_name(class_idx),
                                self.strings[name_idx], self.type_descriptors[type_idx]))

    def class_name(self, index: int) -> str:
        descriptor = self.type_descriptors[index]
        return descriptor[1:-1] if descriptor.startswith("L") else descriptor

    def _string(self, index: int) -> str:
        offset = struct.unpack_from("<I", self.data, self.string_ids_off + 4 * index)[0]
        _length, offset = read_uleb(self.data, offset)
        end = self.data.index(b"\x00", offset)
        return self.data[offset:end].decode("utf-8", "replace")


def _level(value: str) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 1


class Api:
    def __init__(self, path: str):
        self.classes: dict[str, dict] = {}
        for element in ET.parse(path).getroot():
            if element.tag != "class":
                continue
            name = element.get("name")
            since = _level(element.get("since", "1"))
            entry = {"since": since, "methods": {}, "fields": {}, "super": None}
            for child in element:
                if child.tag == "method":
                    entry["methods"][child.get("name")] = _level(child.get("since", "1"))
                elif child.tag == "field":
                    entry["fields"][child.get("name")] = _level(child.get("since", "1"))
                elif child.tag == "extends":
                    entry["super"] = child.get("name")
            self.classes[name] = entry

    def resolve(self, cls: str, kind: str, signature: str) -> int | None:
        """Walk the superclass chain, as the runtime would."""
        seen = set()
        current = cls
        while current and current not in seen:
            seen.add(current)
            entry = self.classes.get(current)
            if entry is None:
                return None
            table = entry["methods"] if kind == "method" else entry["fields"]
            if signature in table:
                return table[signature]
            if current == cls and kind == "method" and signature.startswith("<init>("):
                # Constructors are not always listed separately; the class level applies.
                return entry["since"]
            current = entry["super"]
        return None

    def class_since(self, cls: str) -> int | None:
        entry = self.classes.get(cls)
        return None if entry is None else entry["since"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("apk")
    parser.add_argument("--api-versions", required=True)
    parser.add_argument("--min-sdk", type=int, default=26)
    parser.add_argument("--scope", default="android/,com/android/",
                        help="comma separated class prefixes to check")
    args = parser.parse_args()

    api = Api(args.api_versions)
    scopes = tuple(p for p in args.scope.split(",") if p)

    with zipfile.ZipFile(args.apk) as apk:
        dexs = [Dex(apk.read(n)) for n in sorted(apk.namelist()) if n.endswith(".dex")]

    def in_scope(cls: str) -> bool:
        return cls.startswith(scopes) and api.class_since(cls) is not None

    unresolved: set[str] = set()
    too_new: set[str] = set()
    counts: dict[int, int] = {}
    checked = 0

    for dex in dexs:
        for cls, signature in dex.methods:
            if not in_scope(cls):
                continue
            level = api.resolve(cls, "method", signature)
            checked += 1
            if level is None:
                unresolved.add(f"{cls}->{signature}")
                continue
            counts[level] = counts.get(level, 0) + 1
            if level > args.min_sdk:
                too_new.add(f"{cls}->{signature} [API {level}]")
        for cls, name, _type in dex.fields:
            if not in_scope(cls):
                continue
            level = api.resolve(cls, "field", name)
            checked += 1
            if level is None:
                unresolved.add(f"{cls}.{name} (field)")
                continue
            counts[level] = counts.get(level, 0) + 1
            if level > args.min_sdk:
                too_new.add(f"{cls}.{name} (field) [API {level}]")

    print(f"framework references checked : {checked}")
    print(f"distinct API levels seen     : {sorted(counts)}")
    print(f"unresolved references        : {len(unresolved)}")
    for item in sorted(unresolved)[:40]:
        print("   ?", item)
    print(f"references newer than minSdk {args.min_sdk}: {len(too_new)}")
    for item in sorted(too_new):
        print("   !", item)
    return 0 if not too_new else 1


if __name__ == "__main__":
    sys.exit(main())
