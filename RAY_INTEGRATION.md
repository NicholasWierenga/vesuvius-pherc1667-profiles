# Use RayGuard with the Villa CPU sampler

The optional window commands use [RayGuard at 87d7fd9](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137) and its [public native adapter](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137/evidence/native). Both are external dependencies. This recipe uses the pinned public solver and its analytical triangle and float32 endpoint checks. The optional [independent block exporter](NATIVE-TILES.md) also applies a 0.25-voxel spacing test.

Start beside `qualified_window.py` in a Python 3.12 virtual environment. Use a recent 64-bit GNU g++ with C++20 support, such as MinGW-w64 GCC 16 on Windows. The geometry library uses C++17. The native adapter uses C++20 and GNU-specific compiler flags. Set `CXX` to the GNU driver executable if necessary. Choose unused sibling directories. The first build of the native adapter downloads and verifies [pinned Villa sources](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). Neither build requires CT, CUDA or VC3D.

## Bash

```bash
set -eu
python -m pip install -r requirements.txt
git clone https://github.com/NicholasWierenga/vesuvius-rayguard.git ../rayguard-v1
git -C ../rayguard-v1 checkout --detach 87d7fd9214cfc2f396fa0edd2a9102c53b5ae137
export RAY_ROOT="$(cd ../rayguard-v1 && pwd)"
export RAYS_NATIVE_DIR="$(cd .. && pwd)/rayguard-cpu-v1"
export PYTHONPATH="$RAY_ROOT:$RAY_ROOT/evidence/native"
test "$(git -C "$RAY_ROOT" rev-parse HEAD)" = 87d7fd9214cfc2f396fa0edd2a9102c53b5ae137
(
  cd "$RAY_ROOT"
  python -m rayguard.build
  python evidence/native/build.py --work-dir "$RAYS_NATIVE_DIR"
  python evidence/native/check.py
)
python -c "import rayguard.guard, oracle; print(rayguard.guard.__file__, oracle.__file__)"
python check_native_window.py
```

## Windows PowerShell

```powershell
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Install failed' }
git clone https://github.com/NicholasWierenga/vesuvius-rayguard.git ../rayguard-v1
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
git -C ../rayguard-v1 checkout --detach 87d7fd9214cfc2f396fa0edd2a9102c53b5ae137
if ($LASTEXITCODE -ne 0) { throw 'Pinned checkout failed' }
$RayRoot = (Resolve-Path -LiteralPath ../rayguard-v1).Path
$env:RAYS_NATIVE_DIR = Join-Path (Resolve-Path -LiteralPath ..).Path 'rayguard-cpu-v1'
$env:PYTHONPATH = "$RayRoot;$RayRoot\evidence\native"
if ((git -C $RayRoot rev-parse HEAD) -ne '87d7fd9214cfc2f396fa0edd2a9102c53b5ae137') { throw 'RayGuard revision differs' }
Push-Location -LiteralPath $RayRoot
try {
    python -m rayguard.build
    if ($LASTEXITCODE -ne 0) { throw 'Geometry build failed' }
    python evidence/native/build.py --work-dir $env:RAYS_NATIVE_DIR
    if ($LASTEXITCODE -ne 0) { throw 'Villa adapter build failed' }
    python evidence/native/check.py
    if ($LASTEXITCODE -ne 0) { throw 'Native check failed' }
} finally {
    Pop-Location
}
python -c "import rayguard.guard, oracle; print(rayguard.guard.__file__, oracle.__file__)"
if ($LASTEXITCODE -ne 0) { throw 'Native import failed' }
python check_native_window.py
if ($LASTEXITCODE -ne 0) { throw 'Window check failed' }
```

Keep the environment variables set. In a new shell repeat the path assignments from the same starting directory. The printed module paths should both point into the pinned checkout. `rayguard.guard` loads `rayguard/prisms.dll` on Windows or `rayguard/kernel.so` on Linux. The module named `oracle` is the checkout's `evidence/native/oracle.py`. It loads `oracle.dll` or `oracle.so` directly from `RAYS_NATIVE_DIR`, which must be outside the checkout. There is no separate Oracle package to install. Run both synthetic checks with assertions enabled.

Rebuild both libraries after a revision change. The exporter checks six solver source hashes, which do not prove that a preexisting compiled library matches its sources.

## Restoring the same session without rebuilding

Reactivate the Python 3.12 environment and return to the A1 repository root. The examples below assume the same paths as RAY_INTEGRATION.md. These steps use local files only.

~~~bash
export RAY_ROOT="$(cd ../rayguard-v1 && pwd)"
export RAYS_NATIVE_DIR="$(cd .. && pwd)/rayguard-cpu-v1"
export PYTHONPATH="$RAY_ROOT:$RAY_ROOT/evidence/native"
test "$(git -C "$RAY_ROOT" rev-parse HEAD)" = 87d7fd9214cfc2f396fa0edd2a9102c53b5ae137 || exit 1
python check_native_window.py
~~~

~~~powershell
$RayRoot = (Resolve-Path -LiteralPath ../rayguard-v1).Path
$env:RAYS_NATIVE_DIR = Join-Path (Resolve-Path -LiteralPath ..).Path 'rayguard-cpu-v1'
$env:PYTHONPATH = "$RayRoot;$RayRoot\evidence\native"
if ((git -C $RayRoot rev-parse HEAD) -ne '87d7fd9214cfc2f396fa0edd2a9102c53b5ae137') { throw 'RayGuard revision differs' }
python check_native_window.py
if ($LASTEXITCODE -ne 0) { throw 'Native window check failed' }
~~~

## Use a private strip offline

Use a previously prepared `--tifxyz` bundle, its matching private cache and the pinned overlay file from the profile instructions. Run in the same shell with a fresh output directory.

```sh
python qualified_window.py --mode rayguard --segment 20231122192640 --bundle ../strip --cache ../trace-cache --bands ../overlay-ref/bands.py --out ../qualified
```

Use the original [README strip](README.md#start-with-a-private-strip) and its complete cache for this dense example. For the sparse path see [quick start](QUICK.md). The default mode is bicubic. Select `--mode rayguard` for corrected rays. Read `manifest.json` and the 2D `status.tif` alongside `layers.tif`. Only status **4** passes nine-layer CT support plus continuous and rounded local orientation. A completed export with no passing ray returns 2 and saves a null rectangle. Status 3 retains complete CT with a geometry warning. Incomplete cache coverage stays unresolved. A zero intensity may be measured. The optional `window.tif` contains the largest fully qualified rectangle. Keep all generated data private under the [data terms](https://dl.ash2txt.org/LICENSE.txt).
