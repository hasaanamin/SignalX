"""Build the pinned srsRAN PSS FFT kernel into an external local library."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request


COMMIT = "bef8680d5f9714f3e040e6f9cbc88d7888439b6d"
BASE = f"https://raw.githubusercontent.com/srsran/srsRAN_4G/{COMMIT}"
KERNEL = "lib/src/phy/utils/convolution.c"
KERNEL_SHA256 = "905e2aa3fb19f9a79042f1b3a95a896a008a14ef983380c9689ac0ec084d060b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/srsran-pss"))
    parser.add_argument("--vsdevcmd", type=Path, default=Path(
        "C:/Program Files/Microsoft Visual Studio/18/Community/Common7/Tools/VsDevCmd.bat"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    kernel_file = output/"convolution.c"
    original = kernel_file.read_bytes() if kernel_file.is_file() else b""
    if hashlib.sha256(original).hexdigest() != KERNEL_SHA256:
        with urllib.request.urlopen(f"{BASE}/{KERNEL}", timeout=30) as remote:
            original = remote.read(200_001)
        if hashlib.sha256(original).hexdigest() != KERNEL_SHA256:
            raise RuntimeError("The pinned srsRAN convolution source failed its hash check")
        kernel_file.write_bytes(original)
    license_file = output/"LICENSE"
    if not license_file.is_file():
        with urllib.request.urlopen(f"{BASE}/LICENSE", timeout=30) as remote:
            license_file.write_bytes(remote.read(200_001))
    source = original.decode("utf-8")
    start = source.index("uint32_t srsran_conv_fft_cc_run_opt(")
    end = source.index("uint32_t srsran_conv_fft_cc_run(", start)
    notice = source[:source.index("#include")]
    (output/"srsran_convolution_kernel.inc").write_text(notice+source[start:end], encoding="utf-8")
    adapter = Path(__file__).resolve().parents[1]/"signal_processing/lte/native/srsran_pss_fft_adapter.c"
    library = output/"srsran_pss.dll"
    command = (f'call "{args.vsdevcmd.resolve()}" -arch=x64 >nul && '
               f'cl /nologo /LD /O2 /fp:fast /arch:AVX2 /std:c11 /I"{output}" "{adapter}" /link /OUT:"{library}"')
    subprocess.run('cmd.exe /d /s /c "'+command+'"', cwd=output, check=True)
    manifest = {
        "upstream": f"{BASE}/{KERNEL}",
        "commit": COMMIT,
        "source_sha256": KERNEL_SHA256,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "function": "srsran_conv_fft_cc_run_opt",
        "license": "AGPL-3.0-or-later",
    }
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(library)


if __name__ == "__main__":
    main()
