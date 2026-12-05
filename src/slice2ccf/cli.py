"""Command line: slice2ccf register | register-series | atlas | info | convert | points | qupath-abba"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__


def _setup_logging(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose > 1 else logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S')
    for noisy in ('matplotlib', 'PIL', 'tensorflow', 'h5py', 'absl'):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_register(a):
    from .pipeline import Env, register_section
    from .readers import safe_name
    measure = 'all' if a.measure == 'all' else [m.strip() for m in a.measure.split(',') if m.strip()]
    images = a.images
    if a.name and len(images) > 1:
        sys.exit('--name only works with a single image')
    failed = []
    env = Env.create(a.threads, a.atlas_dir)          # atlas, segmentation model and DeepSlice loaded once
    for img in images:
        name = a.name or safe_name(Path(img).name.split('.')[0])
        out = Path(a.out) if len(images) == 1 and not a.out_per_image else Path(a.out) / name
        try:
            register_section(img, out, channel=a.channel, kind=a.kind, pixel_um=a.pixel_size,
                             atlas_dir=a.atlas_dir, threads=a.threads, deepslice=not a.no_deepslice,
                             baseline=a.baseline, measure=measure, name=name, invert=a.invert,
                             focus=not a.no_focus, env=env)
        except Exception:
            logging.getLogger('slice2ccf').exception('registration of %s failed', img)
            failed.append(img)
    env.release()
    if failed:
        sys.exit(f'{len(failed)} of {len(images)} images failed: {failed}')


def cmd_register_series(a):
    from .series import register_series
    measure = 'all' if a.measure == 'all' else [m.strip() for m in a.measure.split(',') if m.strip()]
    indices = [int(i) for i in a.indices.split(',')] if a.indices else None
    register_series(a.images, a.out, channel=a.channel, kind=a.kind, spacing_um=a.spacing_um, indices=indices,
                    pixel_um=a.pixel_size, atlas_dir=a.atlas_dir, threads=a.threads, deepslice=not a.no_deepslice,
                    baseline=a.baseline, measure=measure, invert=a.invert, focus=not a.no_focus)


def cmd_atlas(a):
    from .atlas import FILES, default_atlas_dir, ensure_atlas, verify
    from .dl.atlas_dl import dl_dir
    from .dl.weights import MODELS, ensure_model, release_url, sha256
    from .dlstages import SETTINGS
    d = Path(a.atlas_dir or default_atlas_dir())
    model = dl_dir(d) / 'models' / SETTINGS['model']
    if a.action == 'download':
        ensure_atlas(d, tuple(a.res), source_dir=a.source)
        ensure_model(model)
        print(f'atlas ready in {d}\nsegmentation model ready: {model}')
    elif a.action == 'verify':
        ok = True
        for k, (good, md5) in verify(d).items():
            print(f'{k:15s} {"missing" if good is None else ("ok" if good else "BAD")} {md5 or ""}')
            ok &= bool(good) or good is None
        if model.exists():
            good = sha256(model) == MODELS[model.name]['sha256']
            print(f'{"model":15s} {"ok" if good else "BAD"} {model}')
            ok &= good
        else:
            print(f'{"model":15s} missing {model}')
        sys.exit(0 if ok else 1)
    else:
        man = d / 'MANIFEST.json'
        print(f'atlas dir: {d}')
        print(man.read_text() if man.exists() else 'not downloaded yet; run `slice2ccf atlas download`')
        print('files:')
        for k, (url, md5, size) in FILES.items():
            print(f'  {k:15s} {size / 1e6:8.1f} MB  {url}')
        info = MODELS[model.name]
        print(f'  {"model":15s} {info["bytes"] / 1e6:8.1f} MB  {release_url(model.name)}')
        print(f'segmentation model: {model} ({"present" if model.exists() else "downloaded on first use"})')


def cmd_info(a):
    from .readers import read_image
    img = read_image(a.image, a.pixel_size)
    print(json.dumps({'image': str(img.path), 'channels': [str(c) for c in img.channel_names],
                      'full_shape_yx': list(img.full_shape_yx), 'full_pixel_um': list(img.full_pixel_um),
                      'read_shape_yx': list(img.shape_yx), 'read_pixel_um': list(img.pixel_um), 'reader': img.meta},
                     indent=1))


def cmd_convert(a):
    from .readers import convert
    print(json.dumps(convert(a.image, a.out, channel=a.channel, pixel_um=a.pixel_size, max_pixel_um=a.max_pixel_um,
                             overwrite=a.overwrite), indent=1))


def cmd_points(a):
    from .points import map_points_csv
    n = map_points_csv(a.result_dir, a.csv, a.output, x_col=a.x_col, y_col=a.y_col, units=a.units, sep=a.sep)
    print(f'{n} points mapped -> {a.output}')


def cmd_qupath_abba(a):
    from .qupath_abba import export_qupath_abba
    try:
        rec = export_qupath_abba(a.result_dir, a.project, entry=a.entry, overwrite=a.overwrite,
                                 tps_spacing_um=a.tps_spacing_um, atlas_dir=a.atlas_dir, force=a.force)
    except (FileNotFoundError, FileExistsError, LookupError, ValueError) as e:
        sys.exit(f'qupath-abba: {e}')
    e = rec['transform']['pixel_to_atlas_error_vs_ccf_tif']
    tr = rec['transform']
    rf = tr['refinement']
    print(f"entry {rec['entry']['id']} ({rec['entry']['name']}): {rec['n_structures']} structures + "
          f"{', '.join(rec['sides'])}; transform with {tr['n_splines']} spline(s) of {tr['n_landmarks_per_spline']} "
          f"landmarks ({rf['n_grid']} on the grid, {rf['n_added']} added), pixel -> atlas within "
          f"{e.get('max_um', float('nan')):.2f} um of ccf.tif (max over {e['n_points']} tissue pixels)")
    for k, f in rec['files'].items():
        print(f'  {k}: {f}')
    rp = rec['roi_pieces']
    print(f"  regions: {rp['n_rectangles']} pixel rectangles kept apart by {2 * rp['shrink_px']:.3f} px gaps "
          f"(up to {100 * rp['gap_area_frac_max']:.3f}% of a region's area)")


def build_parser():
    p = argparse.ArgumentParser(prog='slice2ccf', description=__doc__)
    p.add_argument('--version', action='version', version=f'slice2ccf {__version__}')
    p.add_argument('-v', '--verbose', action='count', default=1)
    sub = p.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('register', help='register coronal section image(s) to the Allen CCFv3')
    r.add_argument('images', nargs='+', help='section images, one section per image, in any supported format '
                   '(README, "Input formats")')
    r.add_argument('--out', '-o', required=True, help='output folder (one subfolder per image if several)')
    r.add_argument('--channel', '-c', default='DAPI', help='registration channel: name or index (default DAPI); '
                   'a nuclear stain works best')
    r.add_argument('--kind', '-k', choices=['whole', 'hemi'], default='whole', help='whole section or one hemisphere')
    r.add_argument('--pixel-size', '--pixel-um', dest='pixel_size', type=float, default=None,
                   help='full-resolution um/px (required if the file has none; overrides the file otherwise)')
    r.add_argument('--reader', choices=['auto', 'bioformats', 'openslide'], default=None,
                    help='image reader (default auto: the native reader for the file extension, else '
                    'OpenSlide or Bio-Formats when installed)')
    r.add_argument('--measure', default='all', help="channels for the region table: 'all' or a comma list")
    r.add_argument('--name', default=None, help='section name (default: file name)')
    r.add_argument('--atlas-dir', default=None, help='atlas cache (default $SLICE2CCF_ATLAS_DIR or the user cache)')
    r.add_argument('--threads', '-j', type=int, default=None, help='CPU threads/processes (default: all available)')
    r.add_argument('--no-deepslice', action='store_true', help='skip DeepSlice (search-based candidates only)')
    r.add_argument('--baseline', action='store_true', help='also run the plain ABBA-like elastix candidate (not chosen)')
    r.add_argument('--invert', action='store_true', help='invert the registration channel (brightfield; untested)')
    r.add_argument('--no-focus', action='store_true', help='skip the focus (sharpness) map')
    r.add_argument('--out-per-image', action='store_true', help='use out/<name>/ even for a single image')
    r.set_defaults(func=cmd_register)

    rs = sub.add_parser('register-series', help='register several sections of one brain together (shared cutting '
                        'angle, positions along one line)')
    rs.add_argument('images', nargs='+', help='one section per image, all from one brain')
    rs.add_argument('--out', '-o', required=True, help='output folder (one subfolder per section + series summary)')
    rs.add_argument('--spacing-um', type=float, default=None,
                    help='distance between consecutive section indices along the cutting axis (um); estimated if omitted')
    rs.add_argument('--indices', default=None, help="comma list of section indices in image order (default: '_s<n>' "
                    "in the file names, else 1..n in the order given); missing sections leave gaps")
    rs.add_argument('--channel', '-c', default='DAPI')
    rs.add_argument('--kind', '-k', choices=['whole', 'hemi'], default='whole')
    rs.add_argument('--pixel-size', '--pixel-um', dest='pixel_size', type=float, default=None)
    rs.add_argument('--reader', choices=['auto', 'bioformats', 'openslide'], default=None,
                    help='image reader (default auto: the native reader for the file extension, else '
                    'OpenSlide or Bio-Formats when installed)')
    rs.add_argument('--measure', default='all')
    rs.add_argument('--atlas-dir', default=None)
    rs.add_argument('--threads', '-j', type=int, default=None)
    rs.add_argument('--no-deepslice', action='store_true')
    rs.add_argument('--baseline', action='store_true')
    rs.add_argument('--invert', action='store_true')
    rs.add_argument('--no-focus', action='store_true')
    rs.set_defaults(func=cmd_register_series)

    at = sub.add_parser('atlas', help='download / verify / show the Allen CCFv3 cache and the segmentation model')
    at.add_argument('action', choices=['download', 'verify', 'info'])
    at.add_argument('--atlas-dir', default=None)
    at.add_argument('--res', type=int, nargs='+', default=[10, 25], choices=[10, 25])
    at.add_argument('--source', default=None, help='folder with already-downloaded Allen files (verified, copied)')
    at.set_defaults(func=cmd_atlas)

    i = sub.add_parser('info', help='channels, pixel size, size and reader of an image')
    i.add_argument('image')
    i.add_argument('--pixel-size', '--pixel-um', dest='pixel_size', type=float, default=None)
    i.add_argument('--reader', choices=['auto', 'bioformats', 'openslide'], default=None,
                    help='image reader (default auto: the native reader for the file extension, else '
                    'OpenSlide or Bio-Formats when installed)')

    cv = sub.add_parser('convert', help='write one channel of any readable image as a pyramidal OME-TIFF')
    cv.add_argument('image')
    cv.add_argument('--out', '-o', required=True, help='output .ome.tif')
    cv.add_argument('--channel', '-c', default='DAPI', help='channel name or index (default DAPI)')
    cv.add_argument('--pixel-size', '--pixel-um', dest='pixel_size', type=float, default=None,
                    help='full-resolution um/px (required if the file has none)')
    cv.add_argument('--max-pixel-um', type=float, default=0.0, help='write the coarsest pyramid level with pixels of '
                    'at most this size (default: full resolution); result coordinates then refer to the converted '
                    'image')
    cv.add_argument('--overwrite', action='store_true')
    cv.add_argument('--reader', choices=['auto', 'bioformats', 'openslide'], default=None,
                    help='image reader (default auto: the native reader for the file extension, else '
                    'OpenSlide or Bio-Formats when installed)')
    cv.set_defaults(func=cmd_convert)
    i.set_defaults(func=cmd_info)

    pt = sub.add_parser('points', help='map points (e.g. QuPath detections) of a registered image to the CCF')
    pt.add_argument('result_dir', help='output folder of `slice2ccf register`')
    pt.add_argument('csv', help='table with x/y columns (full-resolution pixels or um)')
    pt.add_argument('--output', '-o', required=True)
    pt.add_argument('--x-col', default=None, help='default: first of x, X, Centroid X px, Centroid X µm, ...')
    pt.add_argument('--y-col', default=None)
    pt.add_argument('--units', choices=['px', 'um'], default=None, help='default: um if the column name says so, else px')
    pt.add_argument('--sep', default=None, help='column separator (default: tab for .tsv/.txt, else comma)')
    pt.set_defaults(func=cmd_points)

    qa = sub.add_parser('qupath-abba', help="write the QuPath ABBA extension's files (atlas regions, transform, "
                        'ontology) into the image entry of a QuPath project')
    qa.add_argument('result_dir', help='output folder of `slice2ccf register`')
    qa.add_argument('project', help='QuPath project folder (or its project.qpproj)')
    qa.add_argument('--entry', default=None, help='image entry ID or name (default: the entry of the registered '
                    'image file)')
    qa.add_argument('--overwrite', action='store_true', help="replace this atlas's ABBA files in the entry")
    qa.add_argument('--force', action='store_true', help='write even if QuPath reports another image size')
    qa.add_argument('--tps-spacing-um', type=float, default=300.0, help='spacing of the base landmark grid of the '
                    'spline that carries the deformation; landmarks are then added where the spline misses the '
                    'deformation by more than 1 um (default 300)')
    qa.add_argument('--atlas-dir', default=None, help='atlas cache with the Allen structure graph (default: the '
                    "result's)")
    qa.set_defaults(func=cmd_qupath_abba)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    _setup_logging(a.verbose)
    if getattr(a, 'reader', None):
        os.environ['SLICE2CCF_READER'] = a.reader          # read_image follows it in every process
    a.func(a)


if __name__ == '__main__':
    main()
