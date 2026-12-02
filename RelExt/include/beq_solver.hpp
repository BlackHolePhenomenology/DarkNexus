#pragma once
#include <iostream>
#include <memory>
#include <vector>

#include "boltzmann_equations.hpp"
#include "general_model.hpp"
#include "hyper_parameters.hpp"
#include "numerical/StepperDopr853.hpp"
#include "numerical/root_finding.hpp"
#include "utils.hpp"

namespace DT {

class FOFI {
private:
  BeqInfo BI;
  FOCondition foc;
  double xtoday;
  const bool calcFreezeIn;
  bool appr, suppress = false;

public:
  FOFI(AnnihilationAmps &AnAmps, const bool &apprr, const bool &calcFreezeInn)
      : BI(AnAmps), appr(apprr), foc(BI, apprr ? 1.5 : 0.1),
        calcFreezeIn(calcFreezeInn) {};
  void set_appr(const bool &apprr);
  void set_xtoday(const double &xtoday);
  double omega(const double &yield);
  VecDoub calc_contributions(const VecString &channels);
  double operator()(const VecString &channels);
  ~FOFI() {};
};

} // namespace DT
