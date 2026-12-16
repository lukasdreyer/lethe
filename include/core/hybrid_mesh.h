// SPDX-FileCopyrightText: Copyright (c) 2026 The Lethe Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later

#ifndef lethe_hybrid_mesh_h
#define lethe_hybrid_mesh_h

#include <deal.II/base/quadrature.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/reference_cell.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <memory>
#include <vector>

using namespace dealii;

/**
 * @brief Helpers for meshes that mix cell types (hybrid meshes): quadrilaterals
 * and triangles in 2D; hexahedra, tetrahedra, wedges and pyramids in 3D.
 *
 * The solvers keep one finite element, mapping and quadrature per cell type in
 * hp collections. The entry of a cell type has the same index in all
 * collections and in all solvers, fe_index_of(), so that the active FE index
 * of a cell is the same in the DoFHandlers of all physics, and an hp::FEValues
 * of one physics can be reinitialized on the cell of another physics.
 */
namespace HybridMesh
{
  /**
   * @brief The cell types of a hybrid mesh, in the order of the hp
   * collections.
   */
  template <int dim>
  inline std::vector<ReferenceCell>
  reference_cells()
  {
    if constexpr (dim == 2)
      return {ReferenceCells::Quadrilateral, ReferenceCells::Triangle};
    else
      return {ReferenceCells::Hexahedron,
              ReferenceCells::Tetrahedron,
              ReferenceCells::Wedge,
              ReferenceCells::Pyramid};
  }

  /**
   * @brief Index of a cell type in the hp collections built by the functions
   * below.
   */
  inline unsigned int
  fe_index_of(const ReferenceCell &reference_cell)
  {
    if (reference_cell.is_hyper_cube())
      return 0;
    if (reference_cell.is_simplex())
      return 1;
    if (reference_cell == ReferenceCells::Wedge)
      return 2;
    Assert(reference_cell == ReferenceCells::Pyramid, ExcInternalError());
    return 3;
  }

  /**
   * @brief Scalar continuous Lagrange element of a given degree on a cell
   * type. All elements have equidistant support points, so that the degrees
   * of freedom on a face shared by two cell types coincide (for degree 1 and
   * 2, FE_Q with its default Gauss-Lobatto points is the same element).
   */
  template <int dim>
  inline std::unique_ptr<FiniteElement<dim>>
  lagrange_element(const ReferenceCell &reference_cell,
                   const unsigned int   degree)
  {
    if (reference_cell.is_hyper_cube())
      return std::make_unique<FE_Q<dim>>(
        QIterated<1>(QTrapezoid<1>(), degree));
    if (reference_cell.is_simplex())
      return std::make_unique<FE_SimplexP<dim>>(degree);
    if (reference_cell == ReferenceCells::Wedge)
      return std::make_unique<FE_WedgeP<dim>>(degree);
    Assert(reference_cell == ReferenceCells::Pyramid, ExcInternalError());
    return std::make_unique<FE_PyramidP<dim>>(degree);
  }

  /**
   * @brief Scalar discontinuous element of a given degree on a cell type:
   * FE_DGQ on quadrilaterals and hexahedra, and the complete polynomials of
   * the given degree on the other cell types.
   */
  template <int dim>
  inline std::unique_ptr<FiniteElement<dim>>
  dg_element(const ReferenceCell &reference_cell, const unsigned int degree)
  {
    if (reference_cell.is_hyper_cube())
      return std::make_unique<FE_DGQ<dim>>(degree);
    if (reference_cell.is_simplex())
      return std::make_unique<FE_SimplexDGP<dim>>(degree);
    if (reference_cell == ReferenceCells::Wedge)
      return std::make_unique<FE_WedgeDGP<dim>>(degree);
    Assert(reference_cell == ReferenceCells::Pyramid, ExcInternalError());
    return std::make_unique<FE_PyramidDGP<dim>>(degree);
  }

  /**
   * @brief Face quadratures of a cell type: one rule for all faces if they
   * all have the same type, otherwise (wedges and pyramids) one rule per face.
   * This is the form hp::FEFaceValues and KellyErrorEstimator take.
   */
  template <int dim>
  inline hp::QCollection<dim - 1>
  face_quadratures(const ReferenceCell &reference_cell,
                   const unsigned int   n_points_1d)
  {
    bool same_face_types = true;
    for (const unsigned int f : reference_cell.face_indices())
      same_face_types =
        same_face_types && (reference_cell.face_reference_cell(f) ==
                            reference_cell.face_reference_cell(0));

    hp::QCollection<dim - 1> rules;
    for (const unsigned int f : reference_cell.face_indices())
      if (f == 0 || !same_face_types)
        rules.push_back(
          reference_cell.face_reference_cell(f)
            .template get_gauss_type_quadrature<dim - 1>(n_points_1d));
    return rules;
  }

  /**
   * @brief The finite element, mapping and quadratures of each cell type of
   * a scalar field discretized with continuous Lagrange elements, with an
   * isoparametric mapping, or with discontinuous elements, with the mapping
   * of the continuous Lagrange element of the same degree (at least 1).
   *
   * The face quadratures are Gauss rules on quadrilaterals and Gauss-simplex
   * rules on triangles for all cell types, so that the two sides of a face
   * shared by two cell types produce the same points (as required by
   * FEInterfaceValues with face quadratures per element and face).
   */
  template <int dim>
  struct ScalarCollections
  {
    ScalarCollections() = default;

    ScalarCollections(const unsigned int degree,
                      const unsigned int n_quadrature_points_1d,
                      const bool         discontinuous = false)
    {
      for (const ReferenceCell &reference_cell : reference_cells<dim>())
        {
          AssertDimension(fe.size(), fe_index_of(reference_cell));
          const auto element =
            discontinuous ? dg_element<dim>(reference_cell, degree) :
                            lagrange_element<dim>(reference_cell, degree);
          fe.push_back(*element);
          mapping.push_back(MappingFE<dim>(
            *lagrange_element<dim>(reference_cell, std::max(degree, 1u))));
          cell_quadrature.push_back(
            reference_cell.template get_gauss_type_quadrature<dim>(
              n_quadrature_points_1d));
          face_quadrature_collections.push_back(
            face_quadratures<dim>(reference_cell, n_quadrature_points_1d));
        }
    }

    hp::FECollection<dim>                 fe;
    hp::MappingCollection<dim>            mapping;
    hp::QCollection<dim>                  cell_quadrature;
    std::vector<hp::QCollection<dim - 1>> face_quadrature_collections;
  };

  /**
   * @brief Sets the active FE index of each locally owned cell from its type.
   * Must be called before the DoFs are distributed, after every change of the
   * triangulation, since the children of a pyramid are pyramids and
   * tetrahedra.
   */
  template <int dim>
  inline void
  set_active_fe_indices(DoFHandler<dim> &dof_handler)
  {
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        cell->set_active_fe_index(fe_index_of(cell->reference_cell()));
  }
} // namespace HybridMesh

#endif
