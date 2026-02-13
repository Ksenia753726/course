#pragma once
#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include "polynomial.h"
Polynomial FindGCD(Polynomial&, Polynomial&);
void FindExtendedGCD(const Polynomial&, const Polynomial&, Polynomial&, Polynomial&, Polynomial&);

#endif