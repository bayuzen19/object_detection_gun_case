import os
import tempfile
import unittest
from pathlib import Path

import gradio_app  # noqa: F401  (memasang perbaikan os.rename)


class RepeatedUploadTest(unittest.TestCase):
    def test_file_uploaded_before_is_replaced_at_once(self):
        # Gradio memindahkan unggahan dengan os.rename, di Windows gagal kalau tujuannya sudah ada
        with tempfile.TemporaryDirectory() as folder:
            new, old = Path(folder, "new"), Path(folder, "old")
            new.write_text("baru")
            old.write_text("lama")
            os.rename(new, old)
            self.assertEqual(old.read_text(), "baru")
            self.assertFalse(new.exists())


if __name__ == "__main__":
    unittest.main()
