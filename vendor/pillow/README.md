# Pillow for 64-bit Windows

These are unmodified CPython wheels from the [Pillow project's scheduled build on 27 December 2026](https://github.com/python-pillow/Pillow/actions/runs/52039858116). The [build revision](https://github.com/python-pillow/Pillow/tree/83ce0fe3c6169cf12a3571c84960f2cf5129e8b0) includes the [ImageMath fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08). The [Scientific Python nightly channel](https://anaconda.org/channels/scientific-python-nightly-wheels/packages/pillow/overview) replaces files under the same development version. The bridge keeps these two exact files so setup needs neither a compiler nor a mutable nightly URL.

| Distribution | SHA-256 |
| --- | --- |
| `pillow-13.1.0.dev0-cp311-cp311-win_amd64.whl` | `0e732efc4b56c66539d3de6bea705b417ebacad75e8da0a52e1506ebe0652b0a` |
| `pillow-13.1.0.dev0-cp313-cp313-win_amd64.whl` | `658a078c8b91c2576b6f35bc3130923de318cfe492522f04995ce1975841e2ba` |

Each wheel includes the [Pillow MIT-CMU license](https://github.com/python-pillow/Pillow/blob/83ce0fe3c6169cf12a3571c84960f2cf5129e8b0/LICENSE) and third-party notices in `pillow-13.1.0.dev0.dist-info/licenses/LICENSE`. The bundled software inventory is under `pillow-13.1.0.dev0.dist-info/sboms/`. Retain the wheels and their notices together until [the bridge returns to a patched stable release](../../SECURITY.md#pillow-builds).
