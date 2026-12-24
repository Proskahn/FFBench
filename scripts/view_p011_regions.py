"""Show P011 channels and GDLs separately in ParaView, using cell fields.

In ParaView's Python Shell:
    import runpy
    viewer = runpy.run_path('/Users/zhuang/FlowField/scripts/view_p011_regions.py')
    scene = viewer['show_p011'](field='U')

Use field='material' for distinct geometry colors. This creates a new layout
without changing existing views or case files. Numeric fields share one range
across the four displayed regions. Output is optional and separate from the case.
"""

import json
from pathlib import Path

from paraview import simple as pv


CASE_FILE = Path('/Users/zhuang/Desktop/P011-0be4e45387b944e08b9c7a993b76d0c5/P011.foam')
REGIONS = (
    ('Cathode channel', 1, (0.12, 0.45, 0.85), 3),
    ('Cathode GDL', 2, (0.95, 0.55, 0.12), 5),
    ('Anode channel', 7, (0.15, 0.65, 0.40), 4),
    ('Anode GDL', 6, (0.65, 0.30, 0.75), 6),
)
UNITS = {'U': 'm/s', 'p': 'Pa', 'T': 'K', 'heatSource': 'W/m^3',
         'iVol': 'A/m^3', 'lambda': 'dimensionless', 's': 'dimensionless',
         'yr': 'mole fraction', 'yw': 'mole fraction'}


def show_p011(case_file=CASE_FILE, field='U', output_dir=None):
    """Return the reader, four cell-region filters, and a new 2x2 layout."""
    case_file = Path(case_file).expanduser().resolve()
    if case_file.is_dir():
        case_file = case_file / 'P011.foam'
    if not case_file.is_file():
        raise FileNotFoundError(case_file)
    manifest = json.loads((case_file.parent / 'case.json').read_text())
    revision = manifest.get('model_revision', 'unknown revision')

    reader = pv.OpenFOAMReader(registrationName=f'P011 {field}: {case_file.parent.name}',
                              FileName=str(case_file))
    reader.MeshRegions = ['internalMesh']
    reader.Createcelltopointfiltereddata = 0
    reader.SkipZeroTime = 0
    reader.ListtimestepsaccordingtocontrolDict = 0
    reader.Refresh()
    reader.UpdatePipelineInformation()
    required = list(dict.fromkeys(['material', field]))
    missing = set(required) - set(reader.CellArrays.Available)
    if missing:
        raise ValueError(f'Missing cell fields: {sorted(missing)}')
    reader.CellArrays = required
    times = list(reader.TimestepValues)
    if not times:
        raise ValueError('The case contains no readable solution directories')
    final_time = max(times)
    reader.UpdatePipeline(time=final_time)

    layout = pv.CreateLayout(name=f'P011 {field} | {revision} | iteration {final_time:g}')
    layout.SplitHorizontal(0, 0.5)
    layout.SplitVertical(1, 0.5)
    layout.SplitVertical(2, 0.5)
    layout.SetSize(1600, 1000)
    records = []
    for name, material_id, color, slot in REGIONS:
        region = pv.Threshold(registrationName=f'{name} (material {material_id})', Input=reader)
        region.Scalars = ['CELLS', 'material']
        region.ThresholdMethod = 'Between'
        region.LowerThreshold = region.UpperThreshold = material_id
        region.UpdatePipeline(time=final_time)
        count = region.GetDataInformation().GetNumberOfCells()
        if not count:
            raise ValueError(f'No cells found for {name}')

        view = pv.CreateView('RenderView')
        pv.AssignViewToLayout(view=view, layout=layout, hint=slot)
        view.ViewTime = final_time
        view.UseColorPaletteForBackground = 0
        view.BackgroundColorMode = 'Single Color'
        view.Background = [0.97, 0.98, 1.0]
        view.CameraParallelProjection = 1
        display = pv.Show(region, view)
        display.Representation = 'Surface With Edges' if field == 'material' else 'Surface'
        display.EdgeColor = [0.35, 0.35, 0.35]
        display.LineWidth = 0.3
        if field == 'material':
            display.ColorArrayName = ['CELLS', '']
            display.DiffuseColor = display.AmbientColor = color
            data_range = None
            caption = f'{name} | material {material_id}\n{count} cells | iteration {final_time:g}'
        else:
            data_range = region.CellData[field].GetRange(-1 if field == 'U' else 0)
            # Separate LUTs keep previously opened displays unchanged. Their
            # ranges are set identically below, after every ColorBy call.
            association = ('CELLS', field, 'Magnitude') if field == 'U' else ('CELLS', field)
            pv.ColorBy(display, association, separate=True)
            caption = (f'{name} | {field}{" magnitude" if field == "U" else ""}\n'
                       f'{data_range[0]:.4g} to {data_range[1]:.4g} {UNITS.get(field, "")} '
                       f'| iteration {final_time:g}')
            print(f'{name}: {count} cells, {caption.splitlines()[1]}')

        label = pv.Text(registrationName=f'{name}: caption', Text=caption)
        label_display = pv.Show(label, view)
        label_display.WindowLocation = 'Upper Left Corner'
        label_display.Color = [0.08, 0.10, 0.15]
        label_display.FontSize = 14
        bounds = region.GetDataInformation().GetBounds()
        center = [(bounds[2*i] + bounds[2*i+1]) / 2 for i in range(3)]
        span = max(bounds[2*i+1] - bounds[2*i] for i in range(3))
        view.CameraFocalPoint = center
        view.CameraPosition = [center[0]+span, center[1]-1.7*span, center[2]+1.2*span]
        view.CameraViewUp = [0, 0, 1]
        pv.ResetCamera(view)
        view.CameraParallelScale *= 1.18
        records.append((region, view, display, data_range))

    if field != 'material':
        low = min(row[3][0] for row in records)
        high = max(row[3][1] for row in records)
        if low == high:
            # A finite display range for a constant field; captions retain the
            # actual values, including inactive-region zeros for iVol/lambda.
            high = low + max(abs(low)*0.01, 1.0)
        for _, view, display, _ in records:
            lut = display.LookupTable
            # Explicit colors avoid preset-name differences between versions.
            lut.RGBPoints = [0.0, 0.267, 0.005, 0.329,
                             0.25, 0.230, 0.322, 0.546,
                             0.50, 0.128, 0.567, 0.551,
                             0.75, 0.369, 0.789, 0.383,
                             1.0, 0.993, 0.906, 0.144]
            lut.ColorSpace = 'RGB'
            lut.UseLogScale = 0
            lut.AutomaticRescaleRangeMode = 'Never'
            lut.RescaleTransferFunction(low, high)
            display.SetScalarBarVisibility(view, True)
            bar = pv.GetScalarBar(lut, view)
            bar.Title = f'{field} [{UNITS.get(field, "")}]'
            bar.ComponentTitle = 'Magnitude' if field == 'U' else ''
            bar.TitleColor = bar.LabelColor = [0.08, 0.10, 0.15]
            bar.TitleFontSize = bar.LabelFontSize = 12
            bar.ScalarBarLength = 0.40
        print(f'Common linear color range for the four displayed regions: {low:g} to {high:g}')

    pv.SetActiveView(records[0][1])
    pv.SetActiveSource(records[0][0])
    for _, view, _, _ in records:
        pv.Render(view)
    print(f'Loaded {revision}; displaying saved iteration {final_time:g}. Case files unchanged.')
    if output_dir is not None:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f'p011-{field}-regions.png'
        state_path = output_dir / f'p011-{field}-regions.pvsm'
        pv.SaveScreenshot(str(image_path), layout, ImageResolution=[1600, 1000])
        # ParaView saves the whole session, including previously open views.
        pv.SaveState(str(state_path))
        print(f'Saved {image_path}\nSaved {state_path}')
    return dict(reader=reader, regions=[row[0] for row in records],
                views=[row[1] for row in records], layout=layout, time=final_time)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default=str(CASE_FILE))
    parser.add_argument('--field', default='U')
    parser.add_argument('--output')
    args = parser.parse_args()
    show_p011(args.case, args.field, args.output)
