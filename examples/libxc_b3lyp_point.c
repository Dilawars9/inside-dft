/* One unpolarized grid point in atomic units. See the notebook for compilation. */
#include <stdio.h>
#include <xc.h>
#include <xc_funcs.h>

int main(void) {
    xc_func_type func;
    double rho[1] = {0.1}, sigma[1] = {0.03};
    double exc[1], vrho[1], vsigma[1];
    if (xc_func_init(&func, XC_HYB_GGA_XC_B3LYP, XC_UNPOLARIZED) != 0) {
        fprintf(stderr, "Cannot initialize B3LYP\n");
        return 1;
    }
    xc_gga_exc_vxc(&func, 1, rho, sigma, exc, vrho, vsigma);
    printf("%.17g %.17g %.17g %.17g\n",
           exc[0], vrho[0], vsigma[0], xc_hyb_exx_coef(&func));
    xc_func_end(&func);
    return 0;
}
