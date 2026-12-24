"""One assembled P011 fuel cell in an upright orthographic side view.

In ParaView's Python Shell:
    import runpy
    viewer = runpy.run_path('/Users/zhuang/FlowField/scripts/view_p011_components.py')
    scene = viewer['show_components']()

All components retain their original positions in one view. Use cutaway=True
to remove half the width and expose internal components. Case files and
previously opened ParaView views are left unchanged.
"""

from pathlib import Path
from paraview import simple as pv


CASE_FILE = Path('/Users/zhuang/Desktop/P011-0be4e45387b944e08b9c7a993b76d0c5/P011.foam')
COMPONENTS = (
    ('Cathode bipolar plate', (0.32, 0.39, 0.47)),
    ('Cathode channel', (0.12, 0.47, 0.85)),
    ('Cathode GDL', (0.12, 0.72, 0.68)),
    ('Cathode catalyst layer', (0.98, 0.52, 0.10)),
    ('Membrane', (0.96, 0.85, 0.20)),
    ('Anode catalyst layer', (0.86, 0.19, 0.26)),
    ('Anode GDL', (0.60, 0.36, 0.76)),
    ('Anode channel', (0.30, 0.69, 0.26)),
    ('Anode bipolar plate', (0.70, 0.74, 0.79)),
)


def show_components(case_file=CASE_FILE, cutaway=False, output_dir=None):
    case_file = Path(case_file).expanduser().resolve()
    if case_file.is_dir():
        case_file = case_file / 'P011.foam'
    if not case_file.is_file():
        raise FileNotFoundError(case_file)

    reader = pv.OpenFOAMReader(registrationName='P011 assembled fuel cell',
                              FileName=str(case_file))
    reader.MeshRegions = ['internalMesh']
    reader.Createcelltopointfiltereddata = 0
    reader.SkipZeroTime = 0
    reader.ListtimestepsaccordingtocontrolDict = 0
    reader.Refresh()
    reader.UpdatePipelineInformation()
    if 'material' not in reader.CellArrays.Available:
        raise ValueError('This case has no material cell field')
    reader.CellArrays = ['material']
    final_time = max(reader.TimestepValues)
    reader.UpdatePipeline(time=final_time)

    bounds = reader.GetDataInformation().GetBounds()
    center = [(bounds[2*i] + bounds[2*i+1]) / 2 for i in range(3)]
    span = max(bounds[2*i+1] - bounds[2*i] for i in range(3))
    source = reader
    if cutaway:
        source = pv.Clip(registrationName='Assembled cell - half-width cutaway', Input=reader)
        source.ClipType = 'Plane'
        source.ClipType.Origin = center
        source.ClipType.Normal = [0, 1, 0]
        source.Invert = 0
        source.UpdatePipeline(time=final_time)

    layout = pv.CreateLayout(name='P011 components - assembled')
    view = pv.CreateView('RenderView')
    pv.AssignViewToLayout(view=view, layout=layout, hint=0)
    layout.SetSize(1500, 900)
    view.ViewTime = final_time
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = 'Single Color'
    view.Background = [1, 1, 1]
    view.CameraParallelProjection = 1

    display = pv.Show(source, view)
    display.Representation = 'Surface'
    display.Ambient = 0.5
    display.Diffuse = 0.5
    pv.ColorBy(display, ('CELLS', 'material'), separate=True)
    lut = display.LookupTable
    lut.InterpretValuesAsCategories = 1
    lut.Annotations = [item for i, (name, _) in enumerate(COMPONENTS)
                       for item in (str(i), name)]
    lut.IndexedColors = [value for _, color in COMPONENTS for value in color]
    lut.AutomaticRescaleRangeMode = 'Never'
    display.SetScalarBarVisibility(view, True)
    legend = pv.GetScalarBar(lut, view)
    legend.Title = 'Component'
    legend.ComponentTitle = ''
    legend.WindowLocation = 'Upper Right Corner'
    legend.ScalarBarLength = 0.70
    legend.TitleColor = legend.LabelColor = [0.10, 0.12, 0.16]
    legend.TitleFontSize = 15
    legend.LabelFontSize = 13
    legend.DrawNanAnnotation = 0

    title = pv.Text(Text='P011 assembled fuel cell' + (' - cutaway' if cutaway else ''))
    caption = pv.Show(title, view)
    caption.WindowLocation = 'Upper Left Corner'
    caption.Color = [0.10, 0.12, 0.16]
    caption.FontSize = 18
    view.CameraFocalPoint = center
    # Look straight along +y: x is screen-horizontal and z is screen-vertical.
    # No axial offset, elevation, or camera roll remains.
    view.CameraPosition = [center[0], center[1]-2*span, center[2]]
    view.CameraViewUp = [0, 0, 1]
    pv.ResetCamera(view)
    view.CameraParallelScale *= 1.15
    pv.SetActiveView(view)
    pv.SetActiveSource(source)
    pv.Render(view)

    if output_dir is not None:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = 'p011-components-cutaway' if cutaway else 'p011-components-full'
        pv.SaveScreenshot(str(output_dir / (stem + '.png')), layout,
                          ImageResolution=[1500, 900])
        pv.SaveState(str(output_dir / (stem + '.pvsm')))
    return dict(reader=reader, source=source, view=view, layout=layout, display=display)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default=str(CASE_FILE))
    parser.add_argument('--cutaway', action='store_true', help='Expose the internal layers with a half-width cutaway')
    parser.add_argument('--output')
    args = parser.parse_args()
    show_components(args.case, cutaway=args.cutaway, output_dir=args.output)
