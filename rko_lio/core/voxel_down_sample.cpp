// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "voxel_down_sample.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <bonxai/bonxai.hpp>
#include <sophus/se3.hpp>
#include <vector>

namespace rko_lio::core {
// if you need even better runtime-performance, consider using Luca Lobefaro's version of one cycle downsampling here:
// https://github.com/PRBonn/kiss-icp/pull/347
// although it does lead to worse odometry performance in certain situations

std::vector<Eigen::Vector3d> voxel_down_sample(const std::vector<Eigen::Vector3d>& frame, const double voxel_size) {
  // Create a Bonxai VoxelGrid with the specified resolution
  Bonxai::BinaryVoxelGrid grid(voxel_size);
  auto accessor = grid.createAccessor();

  // Insert points into the grid - Bonxai handles the spatial hashing
  for (const auto& point : frame) {
    accessor.setCellOn(grid.posToCoord(point));
  }

  // Extract downsampled points
  std::vector<Eigen::Vector3d> frame_dowsampled;
  frame_dowsampled.reserve(grid.activeCellsCount());

  grid.forEachCell([&](const Bonxai::EmptyVoxel&, const Bonxai::CoordT& coord) {
    // Convert grid index back to world position (center of the voxel)
    Bonxai::Point3D center = grid.coordToPos(coord);
    frame_dowsampled.push_back(Bonxai::ConvertPoint<Eigen::Vector3d>(center));
  });

  return frame_dowsampled;
}

} // namespace rko_lio::core
