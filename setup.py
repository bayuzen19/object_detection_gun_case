from setuptools import setup, find_packages


def parse_requirements(path="requirements.txt"):
    """Baca requirements.txt, buang komentar, baris kosong, dan flag pip (-r, --index-url, dll).

    install_requires hanya menerima spesifikasi paket, jadi opsi pip harus disaring.
    """
    requirements = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            requirements.append(line)
    return requirements


setup(
    name="OBJECT DETECTION USING FASTER RCNN",
    version="0.1",
    author="Bayuzen Ahmad",
    packages=find_packages(),
    install_requires=parse_requirements(),
)
