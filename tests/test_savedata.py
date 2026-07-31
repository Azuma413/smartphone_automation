import json
import unittest

from savedata import map_character_ids, read_new_character_ids


class SaveDataTests(unittest.TestCase):
    def test_read_character_ids(self):
        payload = {
            "keys": ["Other", "CharaNewGetListSaveData"],
            "values": ["{}", json.dumps({"newGetList": [18, 42, 63]})],
        }
        encoded = ("\ufeff" + json.dumps(payload)).encode("utf-8")
        self.assertEqual(read_new_character_ids(encoded), {18, 42, 63})

    def test_map_character_ids(self):
        configured = {"eris": [10], "sara": [20, 21], "rudeus": [30]}
        self.assertEqual(map_character_ids({10, 21}, configured), {"eris", "sara"})


if __name__ == "__main__":
    unittest.main()
