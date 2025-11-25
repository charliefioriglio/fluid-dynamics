#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <string>
#include <omp.h>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _WIN32
#include <direct.h>
#endif

// Using OpenMP to parallelize the code below.


inline void ensure_directory_exists(const std::string &path) {
#ifdef _WIN32
  _mkdir(path.c_str());
#else
  struct stat info;
  if (stat(path.c_str(), &info) != 0) {
    mkdir(path.c_str(), 0755);
  }
#endif
}

double square(double x) { return x * x; }


class fluid_solver_2d {
public:
  fluid_solver_2d(double Lx0, double Ly0, int Nx0, int Ny0, double gamma0,
                  double output_dt0)
      : gamma(gamma0), Lx(Lx0), Ly(Ly0), Nx(Nx0), Ny(Ny0) {
    output_dt = output_dt0;
    dx = Lx / (Nx - 2);
    dy = Ly / (Ny - 2);

    rho.resize(Nx * Ny);
    vx.resize(Nx * Ny);
    vy.resize(Nx * Ny);
    P.resize(Nx * Ny);

    mass.resize(Nx * Ny);
    mom_x.resize(Nx * Ny);
    mom_y.resize(Nx * Ny);
    energy.resize(Nx * Ny);

    rho_tmp.resize(Nx * Ny);
    vx_tmp.resize(Nx * Ny);
    vy_tmp.resize(Nx * Ny);
    P_tmp.resize(Nx * Ny);

    rho_Lx.resize(Nx * Ny);
    rho_Rx.resize(Nx * Ny);
    rho_Ly.resize(Nx * Ny);
    rho_Ry.resize(Nx * Ny);

    vx_Lx.resize(Nx * Ny);
    vx_Rx.resize(Nx * Ny);
    vx_Ly.resize(Nx * Ny);
    vx_Ry.resize(Nx * Ny);
    vy_Lx.resize(Nx * Ny);
    vy_Rx.resize(Nx * Ny);
    vy_Ly.resize(Nx * Ny);
    vy_Ry.resize(Nx * Ny);
    P_Lx.resize(Nx * Ny);
    P_Rx.resize(Nx * Ny);
    P_Ly.resize(Nx * Ny);
    P_Ry.resize(Nx * Ny);

    mass_flux_x.resize(Nx * Ny);
    mass_flux_y.resize(Nx * Ny);
    momx_flux_x.resize(Nx * Ny);
    momx_flux_y.resize(Nx * Ny);
    momy_flux_x.resize(Nx * Ny);
    momy_flux_y.resize(Nx * Ny);
    energy_flux_x.resize(Nx * Ny);
    energy_flux_y.resize(Nx * Ny);

    ensure_directory_exists("outputs256");
  }

  ~fluid_solver_2d() {}

  void primitive_to_conserved() {
    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    const double area = dx * dy;
    const double inv_gamma_minus_one = 1.0 / (gamma - 1.0);
    constexpr double floor_rho = 1.0e-12;
    constexpr double floor_P = 1.0e-12;

    #pragma omp parallel for collapse(2)
    for (int j = 0; j < Ny; ++j) {
      for (int i = 0; i < Nx; ++i) {
        const int idx = i + j * Nx;
        const double rho_c = std::max(rho[idx], floor_rho);
        const double vx_c = vx[idx];
        const double vy_c = vy[idx];
        const double P_c = std::max(P[idx], floor_P);

        const double kinetic = 0.5 * rho_c * (square(vx_c) + square(vy_c));
        const double internal = P_c * inv_gamma_minus_one;

        mass[idx] = rho_c * area;
        mom_x[idx] = rho_c * vx_c * area;
        mom_y[idx] = rho_c * vy_c * area;
        energy[idx] = (kinetic + internal) * area;
      }
    }

    periodic_boundary(mass);
    periodic_boundary(mom_x);
    periodic_boundary(mom_y);
    periodic_boundary(energy);
  }

  void conserved_to_primitive() {
    periodic_boundary(mass);
    periodic_boundary(mom_x);
    periodic_boundary(mom_y);
    periodic_boundary(energy);

    const double inv_area = 1.0 / (dx * dy);
    constexpr double floor_rho = 1.0e-12;
    constexpr double floor_energy = 1.0e-12;

    #pragma omp parallel for collapse(2)
    for (int j = 0; j < Ny; ++j) {
      for (int i = 0; i < Nx; ++i) {
        const int idx = i + j * Nx;

        const double rho_cell = std::max(mass[idx] * inv_area, floor_rho);
        const double vx_cell = mom_x[idx] / std::max(mass[idx], floor_rho * dx * dy);
        const double vy_cell = mom_y[idx] / std::max(mass[idx], floor_rho * dx * dy);

        const double kinetic = 0.5 * rho_cell * (square(vx_cell) + square(vy_cell));
        const double total_energy = std::max(energy[idx] * inv_area, floor_energy);
        const double internal = std::max(total_energy - kinetic, 0.0);
        const double P_cell = std::max((gamma - 1.0) * internal, floor_energy);

        rho[idx] = rho_cell;
        vx[idx] = vx_cell;
        vy[idx] = vy_cell;
        P[idx] = P_cell;
      }
    }

    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);
  }

  void init(const std::vector<double> &rho0, const std::vector<double> &vx0,
            const std::vector<double> &vy0, const std::vector<double> &P0) {
    rho = rho0;
    vx = vx0;
    vy = vy0;
    P = P0;

    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    primitive_to_conserved();
  }

  double find_dt() {
    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    constexpr double cfl_factor = 0.4;
    constexpr double floor_rho = 1.0e-12;
    constexpr double floor_P = 1.0e-12;

    double max_speed = 0.0;

    #pragma omp parallel for reduction(max : max_speed) collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int idx = i + j * Nx;
        const double rho_cell = std::max(rho[idx], floor_rho);
        const double P_cell = std::max(P[idx], floor_P);
        const double vx_cell = vx[idx];
        const double vy_cell = vy[idx];

        const double sound_speed = std::sqrt(gamma * P_cell / rho_cell);
        const double flow_speed = std::sqrt(square(vx_cell) + square(vy_cell));
        max_speed = std::max(max_speed, sound_speed + flow_speed);
      }
    }

    return cfl_factor * std::min(dx, dy) / std::max(max_speed, 1.0e-8);
  }

  void solve(double t0, double t_end) {
    // Solve the fluid equations, starting from t0 and stoping at t_end
    double t = t0;
    int n = 0; // n labels the output file
    while (t < t_end) {
      if (t >= output_dt * n) {
        output(n);
        n += 1;
      }
      double dt = find_dt();
      step(dt);
      t += dt;
    }
  }

  void step(double dt) {
    // extrapolate a half step in time using primitive equations
    primitive_update(0.5 * dt);

    // compute fluxes
    compute_fluxes();

    // update solultion from fluxes
    update_conserved(dt);

    // update primitive variables
    conserved_to_primitive();
  }

  void periodic_boundary(std::vector<double> &f) {
    // copy left/right boundaries for interior rows
    #pragma omp parallel for
    for (int j = 1; j < Ny - 1; ++j) {
      f[0 + j * Nx] = f[(Nx - 2) + j * Nx];
      f[(Nx - 1) + j * Nx] = f[1 + j * Nx];
    }

    // copy bottom/top boundaries for interior columns
    #pragma omp parallel for
    for (int i = 1; i < Nx - 1; ++i) {
      f[i + 0 * Nx] = f[i + (Ny - 2) * Nx];
      f[i + (Ny - 1) * Nx] = f[i + 1 * Nx];
    }

    // set corners
    f[0 + 0 * Nx] = f[(Nx - 2) + (Ny - 2) * Nx];
    f[(Nx - 1) + 0 * Nx] = f[1 + (Ny - 2) * Nx];
    f[0 + (Ny - 1) * Nx] = f[(Nx - 2) + 1 * Nx];
    f[(Nx - 1) + (Ny - 1) * Nx] = f[1 + 1 * Nx];
  }

  void primitive_update(double dt) {
    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    #pragma omp parallel for collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int idx = i + j * Nx;
        const int idx_ip1 = (i + 1) + j * Nx;
        const int idx_im1 = (i - 1) + j * Nx;
        const int idx_jp1 = i + (j + 1) * Nx;
        const int idx_jm1 = i + (j - 1) * Nx;

        const double rho_c = rho[idx];
        const double vx_c = vx[idx];
        const double vy_c = vy[idx];
        const double P_c = P[idx];

        const double drho_dx = (rho[idx_ip1] - rho[idx_im1]) / (2.0 * dx);
        const double drho_dy = (rho[idx_jp1] - rho[idx_jm1]) / (2.0 * dy);
        const double dvx_dx = (vx[idx_ip1] - vx[idx_im1]) / (2.0 * dx);
        const double dvx_dy = (vx[idx_jp1] - vx[idx_jm1]) / (2.0 * dy);
        const double dvy_dx = (vy[idx_ip1] - vy[idx_im1]) / (2.0 * dx);
        const double dvy_dy = (vy[idx_jp1] - vy[idx_jm1]) / (2.0 * dy);
        const double dP_dx = (P[idx_ip1] - P[idx_im1]) / (2.0 * dx);
        const double dP_dy = (P[idx_jp1] - P[idx_jm1]) / (2.0 * dy);

        const double divergence = dvx_dx + dvy_dy;

        rho_tmp[idx] = rho_c - dt * (vx_c * drho_dx + vy_c * drho_dy + rho_c * divergence);

        const double inv_rho = 1.0 / std::max(rho_c, 1.0e-12);
        vx_tmp[idx] = vx_c - dt * (vx_c * dvx_dx + vy_c * dvx_dy + inv_rho * dP_dx);
        vy_tmp[idx] = vy_c - dt * (vx_c * dvy_dx + vy_c * dvy_dy + inv_rho * dP_dy);
        P_tmp[idx] = P_c - dt * (vx_c * dP_dx + vy_c * dP_dy + gamma * P_c * divergence);
      }
    }

    constexpr double floor_value = 1.0e-12;

    #pragma omp parallel for collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int idx = i + j * Nx;
        rho[idx] = std::max(rho_tmp[idx], floor_value);
        vx[idx] = vx_tmp[idx];
        vy[idx] = vy_tmp[idx];
        P[idx] = std::max(P_tmp[idx], floor_value);
      }
    }

    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);
  }

  void extrapolate_to_interface() {
    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    #pragma omp parallel for collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int idx = i + j * Nx;
        const int idx_ip1 = (i + 1) + j * Nx;
        const int idx_im1 = (i - 1) + j * Nx;
        const int idx_jp1 = i + (j + 1) * Nx;
        const int idx_jm1 = i + (j - 1) * Nx;

        const double half_dx = 0.25;
        const double diff_x_rho = rho[idx_ip1] - rho[idx_im1];
        const double diff_x_vx = vx[idx_ip1] - vx[idx_im1];
        const double diff_x_vy = vy[idx_ip1] - vy[idx_im1];
        const double diff_x_P = P[idx_ip1] - P[idx_im1];

        rho_Lx[idx] = rho[idx] - half_dx * diff_x_rho;
        rho_Rx[idx] = rho[idx] + half_dx * diff_x_rho;
        vx_Lx[idx] = vx[idx] - half_dx * diff_x_vx;
        vx_Rx[idx] = vx[idx] + half_dx * diff_x_vx;
        vy_Lx[idx] = vy[idx] - half_dx * diff_x_vy;
        vy_Rx[idx] = vy[idx] + half_dx * diff_x_vy;
        P_Lx[idx] = P[idx] - half_dx * diff_x_P;
        P_Rx[idx] = P[idx] + half_dx * diff_x_P;

        const double diff_y_rho = rho[idx_jp1] - rho[idx_jm1];
        const double diff_y_vx = vx[idx_jp1] - vx[idx_jm1];
        const double diff_y_vy = vy[idx_jp1] - vy[idx_jm1];
        const double diff_y_P = P[idx_jp1] - P[idx_jm1];

        rho_Ly[idx] = rho[idx] - half_dx * diff_y_rho;
        rho_Ry[idx] = rho[idx] + half_dx * diff_y_rho;
        vx_Ly[idx] = vx[idx] - half_dx * diff_y_vx;
        vx_Ry[idx] = vx[idx] + half_dx * diff_y_vx;
        vy_Ly[idx] = vy[idx] - half_dx * diff_y_vy;
        vy_Ry[idx] = vy[idx] + half_dx * diff_y_vy;
        P_Ly[idx] = P[idx] - half_dx * diff_y_P;
        P_Ry[idx] = P[idx] + half_dx * diff_y_P;
      }
    }
  }

  void compute_fluxes() {
    periodic_boundary(rho);
    periodic_boundary(vx);
    periodic_boundary(vy);
    periodic_boundary(P);

    extrapolate_to_interface();

    constexpr double floor_rho = 1.0e-12;
    constexpr double floor_P = 1.0e-12;

    // x-direction fluxes
    #pragma omp parallel for collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 0; i < Nx - 1; ++i) {
        const int left_i = (i == 0) ? (Nx - 2) : i;
        const int right_i = (i == Nx - 2) ? 1 : (i + 1);
        if (right_i >= Nx - 1) {
          continue;
        }

        const int idx_flux = i + j * Nx;
        const int idx_left = left_i + j * Nx;
        const int idx_right = right_i + j * Nx;

        const double rho_L = std::max(rho_Rx[idx_left], floor_rho);
        const double rho_R = std::max(rho_Lx[idx_right], floor_rho);
        const double vx_L = vx_Rx[idx_left];
        const double vx_R = vx_Lx[idx_right];
        const double vy_L = vy_Rx[idx_left];
        const double vy_R = vy_Lx[idx_right];
        const double P_L = std::max(P_Rx[idx_left], floor_P);
        const double P_R = std::max(P_Lx[idx_right], floor_P);

        const double s_L = std::sqrt(gamma * P_L / rho_L) + std::sqrt(square(vx_L) + square(vy_L));
        const double s_R = std::sqrt(gamma * P_R / rho_R) + std::sqrt(square(vx_R) + square(vy_R));
        const double s_max = std::max(s_L, s_R);

        const double Q_mass_L = rho_L;
        const double Q_mass_R = rho_R;
        const double F_mass_L = rho_L * vx_L;
        const double F_mass_R = rho_R * vx_R;
        mass_flux_x[idx_flux] = 0.5 * (F_mass_L + F_mass_R) - 0.5 * s_max * (Q_mass_R - Q_mass_L);

        const double Q_momx_L = rho_L * vx_L;
        const double Q_momx_R = rho_R * vx_R;
        const double F_momx_L = rho_L * square(vx_L) + P_L;
        const double F_momx_R = rho_R * square(vx_R) + P_R;
        momx_flux_x[idx_flux] = 0.5 * (F_momx_L + F_momx_R) - 0.5 * s_max * (Q_momx_R - Q_momx_L);

        const double Q_momy_L = rho_L * vy_L;
        const double Q_momy_R = rho_R * vy_R;
        const double F_momy_L = rho_L * vx_L * vy_L;
        const double F_momy_R = rho_R * vx_R * vy_R;
        momy_flux_x[idx_flux] = 0.5 * (F_momy_L + F_momy_R) - 0.5 * s_max * (Q_momy_R - Q_momy_L);

        const double energy_L = 0.5 * rho_L * (square(vx_L) + square(vy_L)) + P_L / (gamma - 1.0);
        const double energy_R = 0.5 * rho_R * (square(vx_R) + square(vy_R)) + P_R / (gamma - 1.0);
        const double Q_energy_L = energy_L;
        const double Q_energy_R = energy_R;
        const double F_energy_L = (energy_L + P_L) * vx_L;
        const double F_energy_R = (energy_R + P_R) * vx_R;
        energy_flux_x[idx_flux] = 0.5 * (F_energy_L + F_energy_R) - 0.5 * s_max * (Q_energy_R - Q_energy_L);
      }
    }

    // y-direction fluxes
    #pragma omp parallel for collapse(2)
    for (int j = 0; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int bottom_j = (j == 0) ? (Ny - 2) : j;
        const int top_j = (j == Ny - 2) ? 1 : (j + 1);
        if (top_j >= Ny - 1) {
          continue;
        }

        const int idx_flux = i + j * Nx;
        const int idx_bottom = i + bottom_j * Nx;
        const int idx_top = i + top_j * Nx;

        const double rho_L = std::max(rho_Ry[idx_bottom], floor_rho);
        const double rho_R = std::max(rho_Ly[idx_top], floor_rho);
        const double vx_L = vx_Ry[idx_bottom];
        const double vx_R = vx_Ly[idx_top];
        const double vy_L = vy_Ry[idx_bottom];
        const double vy_R = vy_Ly[idx_top];
        const double P_L = std::max(P_Ry[idx_bottom], floor_P);
        const double P_R = std::max(P_Ly[idx_top], floor_P);

        const double s_L = std::sqrt(gamma * P_L / rho_L) + std::sqrt(square(vx_L) + square(vy_L));
        const double s_R = std::sqrt(gamma * P_R / rho_R) + std::sqrt(square(vx_R) + square(vy_R));
        const double s_max = std::max(s_L, s_R);

        const double Q_mass_L = rho_L;
        const double Q_mass_R = rho_R;
        const double F_mass_L = rho_L * vy_L;
        const double F_mass_R = rho_R * vy_R;
        mass_flux_y[idx_flux] = 0.5 * (F_mass_L + F_mass_R) - 0.5 * s_max * (Q_mass_R - Q_mass_L);

        const double Q_momx_L = rho_L * vx_L;
        const double Q_momx_R = rho_R * vx_R;
        const double F_momx_L = rho_L * vx_L * vy_L;
        const double F_momx_R = rho_R * vx_R * vy_R;
        momx_flux_y[idx_flux] = 0.5 * (F_momx_L + F_momx_R) - 0.5 * s_max * (Q_momx_R - Q_momx_L);

        const double Q_momy_L = rho_L * vy_L;
        const double Q_momy_R = rho_R * vy_R;
        const double F_momy_L = rho_L * square(vy_L) + P_L;
        const double F_momy_R = rho_R * square(vy_R) + P_R;
        momy_flux_y[idx_flux] = 0.5 * (F_momy_L + F_momy_R) - 0.5 * s_max * (Q_momy_R - Q_momy_L);

        const double energy_L = 0.5 * rho_L * (square(vx_L) + square(vy_L)) + P_L / (gamma - 1.0);
        const double energy_R = 0.5 * rho_R * (square(vx_R) + square(vy_R)) + P_R / (gamma - 1.0);
        const double Q_energy_L = energy_L;
        const double Q_energy_R = energy_R;
        const double F_energy_L = (energy_L + P_L) * vy_L;
        const double F_energy_R = (energy_R + P_R) * vy_R;
        energy_flux_y[idx_flux] = 0.5 * (F_energy_L + F_energy_R) - 0.5 * s_max * (Q_energy_R - Q_energy_L);
      }
    }
  }

  void update_conserved(double dt) {
    const double dx_scale = dt * dy;
    const double dy_scale = dt * dx;

    #pragma omp parallel for collapse(2)
    for (int j = 1; j < Ny - 1; ++j) {
      for (int i = 1; i < Nx - 1; ++i) {
        const int idx = i + j * Nx;
        const int idx_left = (i - 1) + j * Nx;
        const int idx_down = i + (j - 1) * Nx;

        mass[idx] -= dx_scale * (mass_flux_x[idx] - mass_flux_x[idx_left]) +
                      dy_scale * (mass_flux_y[idx] - mass_flux_y[idx_down]);
        mom_x[idx] -= dx_scale * (momx_flux_x[idx] - momx_flux_x[idx_left]) +
                      dy_scale * (momx_flux_y[idx] - momx_flux_y[idx_down]);
        mom_y[idx] -= dx_scale * (momy_flux_x[idx] - momy_flux_x[idx_left]) +
                      dy_scale * (momy_flux_y[idx] - momy_flux_y[idx_down]);
        energy[idx] -= dx_scale * (energy_flux_x[idx] - energy_flux_x[idx_left]) +
                        dy_scale * (energy_flux_y[idx] - energy_flux_y[idx_down]);
      }
    }

    periodic_boundary(mass);
    periodic_boundary(mom_x);
    periodic_boundary(mom_y);
    periodic_boundary(energy);
  }

  void output(int n) {
    // Write binary output files for rho
    std::ostringstream name_stream;
    name_stream << "outputs256/output_rho_";
    name_stream << std::setfill('0') << std::setw(3) << n << ".bin";
    std::string filename_rho = name_stream.str();

    std::ofstream outfile_rho(filename_rho, std::ios::binary);
    if (!outfile_rho) {
      throw std::runtime_error("Failed to open output file: " + filename_rho);
    }
  
    // Write the rho array to the binary file, stripping the ghost cells. If not for the ghost cells,
    // we would not have needed to do a double loop.
    for (int j = 1; j < Ny - 1; j++) {
      for (int i = 1; i < Nx - 1; i++) {
        int idx = i + j * Nx;
        outfile_rho.write(reinterpret_cast<const char*>(&rho[idx]), sizeof(double));
      }
    }
    
    outfile_rho.close();

    
    // Similarly, write binary output files for vy
    std::ostringstream name_stream_vy;
    name_stream_vy << "outputs256/output_vy_";;
    name_stream_vy << std::setfill('0') << std::setw(3) << n << ".bin";
    std::string filename_vy = name_stream_vy.str();
    std::ofstream outfile_vy(filename_vy, std::ios::binary);  
    if (!outfile_vy) {
      throw std::runtime_error("Failed to open output file: " + filename_vy);
    }
    for (int j = 1; j < Ny - 1; j++) {
      for (int i = 1; i < Nx - 1; i++) {
        int idx = i + j * Nx;
        outfile_vy.write(reinterpret_cast<const char*>(&vy[idx]), sizeof(double));
      }
    }
    outfile_vy.close();
  }

  int Nx, Ny;
  double Lx, Ly;
  double dx, dy;
  double gamma, output_dt;
  std::vector<double> rho, vx, vy, P;                 // primitive variables
  std::vector<double> mass, mom_x, mom_y, energy;     // conserved variables
  // arrays to hold the results during primitive_update
  std::vector<double> rho_tmp, vx_tmp, vy_tmp, P_tmp;
  // arrays of fluxes for each conserved variable:
  std::vector<double> mass_flux_x, mass_flux_y;
  std::vector<double> momx_flux_x, momx_flux_y;
  std::vector<double> momy_flux_x, momy_flux_y;
  std::vector<double> energy_flux_x, energy_flux_y;
  // arrays for extrapolating to cell interfaces:
  std::vector<double> rho_Lx, rho_Ly, rho_Rx, rho_Ry;
  std::vector<double> vx_Lx, vx_Ly, vx_Rx, vx_Ry;
  std::vector<double> vy_Lx, vy_Ly, vy_Rx, vy_Ry;
  std::vector<double> P_Lx, P_Ly, P_Rx, P_Ry;
};

