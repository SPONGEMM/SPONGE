#pragma once

#include "../common.h"

__host__ __device__ __forceinline__ bool Is_Orthogonal_Cell(
    const LTMatrix3& cell)
{
    return cell.a21 == 0.0f && cell.a31 == 0.0f && cell.a32 == 0.0f;
}

// 正交盒均分各轴的余量，避免末格过宽。三斜盒的镜像偏移仍按
// grid_length 计算，保留原分箱方式。
__host__ __device__ __forceinline__ VECTOR Get_Grid_Widths(
    const LTMatrix3& cell, int Nx, int Ny, int Nz, float grid_length)
{
    if (!Is_Orthogonal_Cell(cell)) return VECTOR(grid_length);
    return {cell.a11 / Nx, cell.a22 / Ny, cell.a33 / Nz};
}

// 每轴只搜索相邻两层网格。正交盒收缩时，即使变化量小于半个
// skin，也要在格宽小于搜索半径的一半时重新划分网格。
inline bool Orthogonal_Grid_Needs_Rebuild(const LTMatrix3& cell,
                                          const LTMatrix3& initial,
                                          float grid_length)
{
    return Is_Orthogonal_Cell(cell) &&
           (floorf(cell.a11 / grid_length) < floorf(initial.a11 / grid_length) ||
            floorf(cell.a22 / grid_length) < floorf(initial.a22 / grid_length) ||
            floorf(cell.a33 / grid_length) < floorf(initial.a33 / grid_length));
}
