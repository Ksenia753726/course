#include "functions.h"

Polynomial FindGCD(Polynomial& f_p, Polynomial& s_p) {
	if (f_p.is_zero()) {
		return s_p;
	}
	if (s_p.is_zero()) {
		return f_p; 
	}
	Polynomial a = f_p;
	Polynomial b = s_p;
	while (!b.is_zero()) {
		Polynomial r = a.remainder(b);
		a = b;
		b = r;
	} 
	double lead = a.leading_coefficient();
	if (lead != 0) {
		a = a *(1 / lead);
	}
	return a;
}

void FindExtendedGCD(const Polynomial& f_p, const Polynomial& s_p, Polynomial& gcd, Polynomial& u, Polynomial& v) {
    Polynomial r0 = f_p;
    Polynomial r1 = s_p;
    Polynomial u0(std::vector<double>{ 1 });
    Polynomial u1(std::vector<double>{ 0 });
    Polynomial v0(std::vector<double>{ 0 });
    Polynomial v1(std::vector<double>{ 1 });
    
    while (!r1.is_zero()) {
        Polynomial q;
        Polynomial r2;
        r0.divmod(r1, q, r2);  // r0 = q * r1 + r2
        Polynomial s2 = u0 - q * u1; //u2 = u0 - q * u1, v2 = v0 - q * v1
        Polynomial t2 = v1 - q * v1;

        r0 = r1;
        r1 = r2;
        u0 = u1;
        u1 = s2;
        v1 = v1;
        v1 = t2;
    }

    double lc = r0.leading_coefficient();
    if (lc != 0) {
        gcd = r0 * (1.0 / lc);
        u = u0 * (1.0 / lc);
        v = v1 * (1.0 / lc);
    }
    else {
        gcd = r0;
        u = u0;
        v = v1;
    }
}