#include "../include/beq_solver.hpp"

namespace DT {

void FOFI::set_appr(const bool &apprr) {
  appr = apprr;
  foc.del = appr ? 1.5 : 0.1;
}

void FOFI::set_xtoday(const double &xtodayy) { xtoday = xtodayy; }

double FOFI::omega(const double &yield) { return 2.742e8 * BI.AA.MDM * yield; }

double FOFI::operator()(const VecString &channels) {
  if (!BI.tac.sort_inimasses(channels)) {
    BI.tac.clear_state(true);
    return 0.;
  }

  double res, ystart, xstart;

  if (calcFreezeIn) {
    xstart = BI.AA.MDM / 5000.;
    ystart = 0.;
  } else {
    xstart = 50.;
    double xtemp = xstart;
    double y1, y2 = foc(xtemp);
    for (xstart = 48.; xstart > 3.; xstart -= 2.) {
      y1 = foc(xstart);
      if (y1 * y2 < 0) {
        xstart = bisec_to_x(foc, xstart, xtemp, secant_eps);
        break;
      }
      xtemp = xstart;
      y2 = y1;
    }

    if (xstart < 5.) {
      if (!suppress)
        std::cout << "Freeze-out temperature could not be found.\n";
      BI.tac.clear_state(true);
      return 0.;
    }

    ystart = (1. + foc.del) * BI.yeq(xstart);
  }

  if (appr && !calcFreezeIn) {
    FOAppr foa(BI);
    res = adap_gauss_kronrod_15(foa, xstart, xtoday, 1e-4);
    res = 1. / ystart - res;
    res = 1. / res;
  } else {
    FOFull fof(BI);
    Output out(0);
    Odeint<StepperDopr853<FOFull>> ode(ystart, xstart, xtoday, 0., 1e-12, 1e-5,
                                       0., out, fof);
    ode.integrate();
    res = ystart;
    std::ofstream outfile("../FI2.dat");
    for (size_t i = 0; i < out.get_count(); i++) {
      outfile << out.xsave[i] << "\t" << out.ysave[i] << "\t"
              << BI.yeq(out.xsave[i]) << "\n";
    }
    outfile.close();
  }

  BI.tac.clear_state(true);
  return omega(res);
}

VecDoub FOFI::calc_contributions(const VecString &channels) {
  VecDoub res(channels.size());
  FOAppr foa(BI);
  size_t i;
  double yield;
  double sum = 0.;
  suppress = true;
  for (i = 0; i < channels.size(); i++) {
    res[i] = operator()({channels[i]});
    res[i] = res[i] == 0. ? 0. : 1. / res[i];
    sum += res[i];
  }
  for (i = 0; i < res.size(); i++)
    res[i] /= sum;
  suppress = false;
  return res;
}

} // namespace DT
