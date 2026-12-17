from __future__ import annotations

from ..._utils import is_dict, is_list


def _has_indexed_entries(value: object) -> bool:
    return is_list(value) and any(is_dict(entry) and "index" in entry for entry in value)


def _is_repeated_identity(*, parent_key: object, key: object, acc_value: str, delta_value: str) -> bool:
    # A streamed tool call is identified by `id` and `function.name`; some
    # OpenAI-compatible providers repeat those in every chunk instead of
    # sending them once. Appending a repeat would corrupt the identity
    # ("call_s" -> "call_scall_s"), while genuinely split fragments
    # ("get_" + "weather") must still merge.
    if acc_value != delta_value:
        return False
    return key == "id" or (key == "name" and parent_key == "function")


def accumulate_delta(acc: dict[object, object], delta: dict[object, object]) -> dict[object, object]:
    return _accumulate_delta(acc, delta, parent_key=None)


def _accumulate_delta(
    acc: dict[object, object], delta: dict[object, object], *, parent_key: object
) -> dict[object, object]:
    for key, delta_value in delta.items():
        if key not in acc or acc[key] is None:
            if _has_indexed_entries(delta_value):
                # Even the first indexed list must be merged: one chunk can
                # contain several fragments for the same index.
                acc[key] = []
            else:
                acc[key] = delta_value
                continue

        acc_value = acc[key]

        # the `index` property is used in arrays of objects so it should
        # not be accumulated like other values e.g.
        # [{'foo': 'bar', 'index': 0}]
        #
        # the same applies to `type` properties as they're used for
        # discriminated unions
        if key == "index" or key == "type":
            acc[key] = delta_value
            continue

        if isinstance(acc_value, str) and isinstance(delta_value, str):
            if _is_repeated_identity(parent_key=parent_key, key=key, acc_value=acc_value, delta_value=delta_value):
                continue
            acc_value += delta_value
        elif isinstance(acc_value, (int, float)) and isinstance(delta_value, (int, float)):
            acc_value += delta_value
        elif is_dict(acc_value) and is_dict(delta_value):
            acc_value = _accumulate_delta(acc_value, delta_value, parent_key=key)
        elif is_list(acc_value) and is_list(delta_value):
            # for lists of non-dictionary items we'll only ever get new entries
            # in the array, existing entries will never be changed
            # An empty accumulator cannot tell us whether this is an indexed
            # list. Inspect the delta before taking the append-only path.
            if all(isinstance(x, (str, int, float)) for x in acc_value) and (
                acc_value or not _has_indexed_entries(delta_value)
            ):
                acc_value.extend(delta_value)
                continue

            for delta_entry in delta_value:
                if not is_dict(delta_entry):
                    raise TypeError("Unexpected list delta entry is not a dictionary")

                try:
                    index = delta_entry["index"]
                except KeyError as exc:
                    raise RuntimeError("Expected list delta entry to have an `index` key") from exc

                if not isinstance(index, int):
                    raise TypeError("Unexpected, list delta entry `index` value is not an integer")

                try:
                    acc_entry = acc_value[index]
                except IndexError:
                    acc_value.insert(index, delta_entry)
                else:
                    if not is_dict(acc_entry):
                        raise TypeError("not handled yet")

                    acc_value[index] = _accumulate_delta(acc_entry, delta_entry, parent_key=key)

        acc[key] = acc_value

    return acc
