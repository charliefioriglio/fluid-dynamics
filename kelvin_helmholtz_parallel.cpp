#include "fluid_solver_2d_parallel.h"
#include <cmath>
#include <vector>
#include <algorithm>


int main() {
  const double Lx = 1.0;
  const double Ly = 1.0;
  const int interior_Nx = 512;
  const int interior_Ny = 512;
  const int Nx = interior_Nx + 2;
  const int Ny = interior_Ny + 2;

  const double gamma = 5.0 / 3.0;
  const double output_dt = 0.01;
  fluid_solver_2d solver(Lx, Ly, Nx, Ny, gamma, output_dt);

  std::vector<double> rho(Nx * Ny);
  std::vector<double> vx(Nx * Ny);
  std::vector<double> vy(Nx * Ny);
  std::vector<double> P(Nx * Ny);

  const double dx = Lx / (Nx - 2);
  const double dy = Ly / (Ny - 2);

  const double a = 0.25;
  const double b = 0.75;
  const double rho_d = 4.0;
  const double rho0 = 1.0;
  const double v0 = 0.5;
  const double P0 = 2.5;
  const double v_small = 0.01;
  constexpr double pi = 3.14159265358979323846;
  const double k = 4.0 * pi;
  const double sigma = 0.05;


  for (int j = 0; j < Ny; ++j) {
    const double y = (j - 0.5) * dy;
    const double gaussian_a = std::exp(-square((y - a) / sigma));
    const double gaussian_b = std::exp(-square((y - b) / sigma));

    for (int i = 0; i < Nx; ++i) {
      const double x = (i - 0.5) * dx;
      const int idx = i + j * Nx;

      const bool in_slab = (y >= a) && (y <= b);
      rho[idx] = in_slab ? rho_d : rho0;
      vx[idx] = in_slab ? v0 : -v0;
      vy[idx] = v_small * std::sin(k * x) * (gaussian_a + gaussian_b);
      P[idx] = P0;
    }
  }

  solver.init(rho, vx, vy, P);

  const double t0 = 0.0;
  const double t_end = 2.5;
  solver.solve(t0, t_end);

  return 0;
}