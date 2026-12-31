"""Convert Bichon HDF5 output to Gmsh (.msh) or VTK (.vtu).

Only h5py + numpy are needed for the Gmsh path (as the README promises);
vtk/pyvista/numpy_indexed are imported lazily inside the VTK converter so
`pip install meshio h5py numpy` is enough for .msh conversion.
"""

import os
import sys

import h5py
import numpy as np

# Node-order permutations from Bichon's internal codec ordering to Gmsh
# ordering, applied as cells[:, reorder].
GMSH_REORDER = {
    # tetra20 (P3)
    20: np.array([0, 1, 2, 3, 4, 5, 7, 9, 8, 6, 13, 10, 15, 12, 14, 11, 16,
                  17, 18, 19]),
    # tetra35 (P4)
    35: np.array([0, 1, 2, 3, 4, 16, 5, 7, 18, 9, 8, 17, 6, 13, 19, 10, 15,
                  21, 12, 14, 20, 11, 22, 24, 23, 25, 26, 31, 27, 32, 29,
                  33, 28, 30, 34]),
    # triangle15 (P4 surface), previously claimed in the README but missing
    15: np.array([0, 1, 2, 3, 9, 4, 6, 11, 8, 7, 10, 5, 12, 14, 13]),
}

GMSH_TAG = {15: "triangle15", 20: "tetra20", 35: "tetra35"}


def _load_lagr_cells(file1):
    with h5py.File(file1, "r") as fp:
        missing = [k for k in ("lagr", "cells") if k not in fp]
        if missing:
            raise ValueError(
                f"{file1} is missing dataset(s) {missing}; this looks like "
                "a shell-only or incomplete output file")
        lagr, cells = fp["lagr"][()], fp["cells"][()]
    if lagr.ndim != 2 or lagr.shape[1] != 3 or lagr.shape[0] == 0:
        raise ValueError(f"lagr must be a non-empty Nx3 array, got {lagr.shape}")
    if not np.all(np.isfinite(lagr)):
        raise ValueError("lagr contains non-finite coordinates")
    if cells.ndim != 2 or cells.shape[0] == 0:
        raise ValueError(f"cells must be a non-empty 2D array, got {cells.shape}")
    if cells.min() < 0 or cells.max() >= lagr.shape[0]:
        raise ValueError("cells contain node indices out of range for lagr")
    return lagr, cells


def reorder_triangle15(cells):
    """Reorder (n, 15) triangle connectivity from Bichon to Gmsh ordering."""
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != 15:
        raise ValueError(f"triangle15 cells must be Nx15, got {cells.shape}")
    return cells[:, GMSH_REORDER[15]]


def convert_cutet(file1, file2):
    """Convert the default output mesh (tetra20/tetra35, or triangle15
    surface cells) to Gmsh format."""
    import meshio

    lagr, cells = _load_lagr_cells(file1)
    num = cells.shape[1]
    if num not in GMSH_REORDER:
        raise ValueError(
            f"unsupported cell size {num}; only triangle15, tetra20 (P3) "
            "and tetra35 (P4) are hard-coded")
    meshio.gmsh.write(
        file2,
        meshio.Mesh(points=lagr,
                    cells=[(GMSH_TAG[num], cells[:, GMSH_REORDER[num]])]))


def codec_to_points(codec):
    codec_op = np.eye(4)[codec].mean(axis=1)
    points = codec_op @ np.vstack([np.zeros(3), np.eye(3)])
    return points


def codec_to_n(co):
    return [k for i, j in enumerate(co) for k in [i] * j]


def vtk_reordering(order, precision=5):
    # Lazy imports: only the VTK path needs these heavy/optional packages.
    import numpy_indexed as npi

    from curve.fem_generator import tuple_gen
    from vtk_node_ordering import vtk_node_ordering

    vtk_points = vtk_node_ordering(order)
    codec = np.array(tuple_gen(order=order, var_n=3))

    auto_cod_n = np.array([codec_to_n(c) for c in codec])
    auto_points = codec_to_points(auto_cod_n)
    reorder = npi.indices(np.round(auto_points, precision),
                          np.round(vtk_points, precision), axis=0)
    # npi.indices returns -1 for coordinates with no match; using that as
    # an index would silently substitute the last node of every cell.
    if np.any(reorder < 0):
        raise ValueError(
            "coordinate matching failed: some VTK node positions have no "
            "counterpart in the Bichon ordering")
    if sorted(reorder.tolist()) != list(range(len(reorder))):
        raise ValueError("coordinate matching did not produce a permutation")
    return reorder


def convert_vtk(file1, file2):
    import pyvista as pv
    import vtk

    lagr, cells = _load_lagr_cells(file1)

    n_points_per_cell = cells.shape[1]
    n_cells = cells.shape[0]

    shape_order = {10: 2, 20: 3, 35: 4, 56: 5}
    if n_points_per_cell not in shape_order:
        raise ValueError(
            f"unsupported tetrahedron size {n_points_per_cell}; "
            f"expected one of {sorted(shape_order)}")
    order = shape_order[n_points_per_cell]
    reorder = vtk_reordering(order)

    cells = cells[:, reorder]

    cell_type = np.array([vtk.VTK_LAGRANGE_TETRAHEDRON] * n_cells)
    vtk_cells = np.hstack(
        [np.ones((n_cells, 1), dtype=np.int32) * n_points_per_cell, cells])
    grid = pv.UnstructuredGrid(vtk_cells, cell_type, lagr)
    grid.save(file2)


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} input.h5 output.msh|output.vtu",
              file=sys.stderr)
        return 2
    file_extension = os.path.splitext(argv[2])[-1]
    if file_extension == ".msh":
        convert_cutet(argv[1], argv[2])
    elif file_extension == ".vtu":
        convert_vtk(argv[1], argv[2])
    else:
        print(f"file type {file_extension} not supported. Use gmsh (.msh) "
              "for P4 or .vtu for arbitrary order", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
