#***********************************************************************************************************************************************************************#
# Solving Chevalier and Parker equations using RK-4 Method                                                   	   					                #
#   			                                                         			 								#
#                                                   			          			 								#
# Program - Chevalier-Parker_Soltions.py                           			               			 								        #
#                                                          			   			 								#
# Sujith Ranasinghe                                           						 								#
# 19 - MAR - 2019                                             					  	 								#
#                                                             						 							               					 								        #                                                             						 								#
#***********************************************************************************************************************************************************************#

import math
import array
import numpy as np
import matplotlib.pyplot as plt

#***********************************************************************************************************************************************************************#

# User input
n = float(input("Enter ejecta density profile n (>5): "))               # Ejecta density profile: rho = t^(-3)(r/tg)^(-n) (Chevalier 1982). n > 5.                       
s = float(input("Enter ambient density profile s (0 or 2): "))          # Ambient density profile: rho = q*r^(-s) (Parker 1963). s is either 0 or 2.

h_input = input("Enter step size h (press Enter for default 1e-5): ")   # Step size h in RK-4 method.
h = float(h_input) if h_input else 1e-5

# Defining constants 
lamda = (n-s)/float(n-3)           			# Similarity exponent lambda (Parker (1963) and Chevalier (1982)).
gamma = 5/float(3)              			# Adibatic index is 5/3 (Parker (1963) and Chevalier (1982)).


#***********************************************************************************************************************************************************************#

#***********************************************************************************************************************************************************************#

# Defining the initial/boundary conditions for the Chevalier solutions (Chevalier 1982) from eqs 13, 14 and 15.
# Physical quantities for r (radius), u (velocity), p (pressure) and rho (density) initial values as given in eqs 5 -9

U_02 = 0.25*((3/lamda)+1)				# Initial condition of the similarity variable U (eq 13).
U2 =  [U_02]  	                                        # Array for U is defined with the initial value.

P_02 = 0.75*((1 - (1/lamda))**2)			# Initial condition of the similarity variable P (eq 15).
P2 = [P_02]     					# Array for P is defined with the initial value.

Omega_02 = 4                      			# Initial condition of the similarity variable Omega (eq 13). g from eq 1 is a constant and set to 1
Omega2 = [Omega_02]					# Array for Omega is defined with the initial value.

C2_02 = gamma*((P_02)/(Omega_02))          		# Initial condition of Speed of sound C (or C^2) (eq 9)
C22 = [C2_02]						# Array for C^2 is defined with the initial value.

eta_02 = 1						# Similatiry variable eta, where eta = t^{-1}*r^{lambda}. Eta is 1.
eta2  = [eta_02]					# Array for eta is defined with the initial value.
eta22 = []

r_02 = eta_02**(1/lamda)				# Radius as given in equation 5.
r2 = [r_02]						# Array for r2 is defined with the initial value.

u_02 = r_02*U_02					# Initial value of the physical quanitiy u as given in eq 7.
u2 = [u_02]						# Array for u is defined with the initial value.

p_02 = (r_02**(2-n))*P_02				# Initial value of the physical quanitiy p as given in eq 6.
p2 = [P_02]						# Array for p is defined with the initial value.

rho_02 = (r_02**(-n))*gamma*(P_02/C2_02)		# Initial value of the physical quanitiy rho (density) as given in eq 8.
rho2 = [rho_02]						# Array for rho is defined with the initial value.

U_c2 = 1/float(lamda)					# The boundary condition at the contact discontinuity.

R2 = [1]						# Array for R2 is defined with the initial value, where R2 = 1/r2


#***********************************************************************************************************************************************************************#

# Defining the function to solve the fluid equations presented by Chevvalier (1982) eqs 10 -12. 
# The equations are matix form and Cramer's rule is used to solve for each derivative.
 
def f2(U,C2,P,eta):					# The function defined to return the solution of each derivative.
	global fP2, fU2, fC22				# Defined global variables (solutions of d_P/d_eta, d_U/d_eta  and d_(C^2)/d_eta  
	
	alphalU = (lamda*U)-1				# Defined for simplicity. (lamda*U)-1 repeats it self through out the system of eqs

# Each element of the matrix defined as in the algorithm implimentation section of the project report, snd follows the form of "Ax = B".
# Variables are defined as 'a' for elements of the matrix A, 1,2 and 3 for the row number. P, U and C2 for the similarity variables. p to denote prime.
 
	a1Pp    = (lamda/gamma)*(C2/P)	
	a1Up    = alphalU


	a2Pp    = alphalU/P
	a2Up    = lamda
	a2C2p   = -alphalU/C2

	a3Pp    = alphalU*(1-gamma)
	a3C2p   = (alphalU*gamma*P)/C2

	b1      = U - (U**2) - (((2 -n)*C2)/gamma)
	b2      = -(n-3)*(1-U)
	b3      = -P*((n-5) - (gamma*(n -3)) - (U*(n-2-(n*gamma))))

	APUC2p  = (a2C2p*a1Up*a3Pp) + (a3C2p*((a1Pp*a2Up) - (a2Pp*a1Up)))
	AUC2p   = (a2C2p*a1Up*b3) + (a3C2p*((a2Up*b1) - (a1Up*b2)))        
	APC2p   = (-a2C2p*((a1Pp*b3) - (a3Pp*b1))) + (a3C2p*((a1Pp*b2) - (a2Pp*b1)))
	APUp    = (-a1Up*((a2Pp*b3) - (a3Pp*b2))) + (a2Up*((a1Pp*b3) - (a3Pp*b1)))

# Solution of the derivative
	fP2	= (1/(eta*APUC2p))*AUC2p
	fU2  	= (1/(eta*APUC2p))*APC2p		
	fC22    = (1/(eta*APUC2p))*APUp

	return fP2, fU2, fC22

def rk42(U,C2,P,eta):
	global zU2, zP2, zC22

	f2(U,C2,P,eta)
	k1U = fU2
	k1C2 = fC22
	k1P = fP2
	
	f2((U + (0.5*k1U*h)), (C2 + (0.5*k1C2*h)), (P + (0.5*k1P*h)), (eta + (0.5*h)))
	k2U = fU2
	k2C2 = fC22
	k2P = fP2


	f2((U + (0.5*k2U*h)), (C2+ (0.5*k2C2*h)), (P + (0.5*k2P*h)), (eta + (0.5*h)))
	k3U = fU2
	k3C2 = fC22
	k3P = fP2

	
	f2((U + (k3U*h)), (C2 + (k3C2*h)), (P + (k3P*h)), (eta + (h)))
	k4U = fU2
	k4C2 = fC22
	k4P = fP2
	
	zU2= (((k1U + (2*k2U) +(2*k3U) + k4U)*h)/6)
	zC22 = (((k1C2 + (2*k2C2) +(2*k3C2) + k4C2)*h)/6)
	zP2 = (((k1P + (2*k2P) +(2*k3P) + k4P)*h)/6)
	
	return zU2, zP2, zC22


# Numerical solutions of the Chevalier equations. 

c = 0							# Counter, c = 0. Starting eta =1 and the loop ends when U2 = Uc2.
while  U2[c] >= U_c2:				
	eta12 = eta2[c] + h				# eta_{i+1} = eta_i + h where h is the step size.
	eta2.append(eta12)				# Appends the eta value in to the array.

	r12 = eta12**(1/lamda) 				# Radius from eq 5.
	r2.append(r12)					# Appends the radius in to the array.
	R2.insert(0,1/r12)				# the Radius R2 is the inverted value of r.
	
	#f2(U2[c],C22[c],P2[c],eta2[c])			# Calls the function with the updated variable values.
	rk42(U2[c],C22[c],P2[c], eta2[c])
	
	P12 = P2[c] + zP2				# Updating P2. 
	P2.append(P12)					# Appends P2 in to the array.

	U12 = U2[c] + zU2				# Updating U2.
	U2.append(U12)					# Appends the U2 in to the array.
	 	
	C212 = C22[c] + zC22			        # Updating C^2
	C22.append(C212)				# Appends the C^2 in to the array.						
		
	u12 = U12*r12					# Calculates physical variable u (eq 7). t is set to 1.
	u2.append(u12)					# Appends the u2 in to the array.
	
	p12 = (r12**(2-n))*P12				# Calculates physical variable p (eq 6). t is set to 1
	p2.append(p12)					# Appends the p2 in to the array.
	rho12 = (r12**(-n))*gamma*(P12/C212)            # Calculates physical variable rho (eq 8). t is set to 1
	rho2.append(rho12)		                # Appends the rho2 in to the array.
	c += 1

#***********************************************************************************************************************************************************************#

# Defining the initial/boundary conditions for the Parker equations (Parker, 1963) from eqs 8.21, 8.22 and 8.23.
# Physical quantities for r (radius), u (velocity), p (pressure) and rho (density) initial values as given in eqs 8.13 - 8.15.

U_01 = 2/(lamda*(gamma + 1))				# Initial condition of U. 
U1= [U_01]                       			# Array for U is defined with the inital value.

P_01 = 2/((lamda**2)*(gamma +1))  			# Initial condition of P.
P1 = [P_01]     					# Array for P is defined with the inital value.

Omega_01 = (gamma + 1)/(gamma - 1)     			# Initial condition of Omega.
Omega1 = [Omega_01]					# Array for Omega is defined with the inital value.


C2_01 = gamma*((P_01)/(Omega_01))       		# Initial condition of Speed of sound C (or C^2).
C21 = [C2_01]						# Array for C^2 is defined with the inital value.

eta_01 = 1						# Similatiry variable eta, where eta = t^{-1}*r^{lambda}
eta1 = [eta_01]						# Array for eta is defined with the inital value.

r_01 = eta_01**(1/lamda)				# Radius as given as eta = t*r^(-lambda).
r1 = [r_01]						# Array for r1 is defined with the initial value.

u_01 = (1/r_01)*U_01					# Initial value of the physical quanitiy u as given in eq 8.6.
u1 = [u_01]						# Array for u is defined with the initial value.

p_01 = ((1/r_01)**(2-s))*P_01				# Initial value of the physical quanitiy p as given in eq 8.8.	
p1 = [P_01]						# Array for p is defined with the initial value.

rho_01 = ((1/r_01)**(-s))*gamma*(P_01/C2_01)		# Initial value of the physical quanitiy rho (density) as given in eq 8.7.
rho1 = [rho_01]						# Array for rho is defined with the initial value.

U_c1 = 1/float(lamda)			   		# The boundary condition at the contact discontinuity. (eq 8.26)

#***********************************************************************************************************************************************************************#

# Defining the functions of the ODEs defined by Parker (1963).


# Defining the function for equation 8.21 - 8.23 in Parker (1963). 
def f1(U,C2,P,eta):
	global fU1, fP1, fC21
	
	fU1 = (U*(1 - U)*(1 - (lamda*U)) + ((C2/gamma)*(((2*lamda) - 2 + s) - (3*gamma*lamda*U))))/((((1 - (lamda*U))**2) - ((lamda**2)*C2))*eta )

	fC21 = (2 + (U*(1 - (3*lamda) - (3*gamma) + (lamda*gamma))) + (2*gamma*lamda*(U**2)) + ((C2/(1 - (lamda*U)))*((-2*(lamda**2)/gamma) -(s*lamda/gamma) -(2*lamda) + (s*lamda) + ((2*lamda)/gamma) + (2*(lamda**2)*U)))) / (eta*(((1 - (lamda*U))**2) - ((lamda**2)*C2))/C2)

	fP1 = (2 + U*(s - 2 - (2*lamda) + (gamma*lamda) - (3*gamma)) + ((lamda*(U**2))*(2 - s + (2*gamma))) + (lamda*C2*(s -2))) / ((((1 - (lamda*U))**2) - ((lamda**2)*C2))*(eta/P))
	
	return fU1, fP1, fC21

def rk41(U,C2,P,eta):
	global zU1, zP1, zC21

	f1(U,C2,P,eta)
	k1U = fU1
	k1C2 = fC21
	k1P = fP1

	f1((U + (0.5*k1U*h)), (C2 + (0.5*k1C2*h)), (P + (0.5*k1P*h)), (eta + (0.5*h)))
	k2U = fU1
	k2C2 = fC21
	k2P = fP1
	
	f1((U + (0.5*k2U*h)), (C2 + (0.5*k2C2*h)), (P + (0.5*k2P*h)), (eta + (0.5*h)))
	k3U = fU1
	k3C2 = fC21
	k3P = fP1
	
	f1((U + (k3U*h)), (C2 + (k3C2*h)), (P + (k3P*h)), (eta + (h)))
	k4U = fU1
	k4C2 = fC21
	k4P = fP1
	
	zU1 = (((k1U + (2*k2U) +(2*k3U) + k4U)*h)/6)
	zC21 = (((k1C2 + (2*k2C2) +(2*k3C2) + k4C2)*h)/6)
	zP1 = (((k1P + (2*k2P) +(2*k3P) + k4P)*h)/6)
		

	return zU1, zP1, zC21




c = 0							# Counter, c = 0. Starting eta =1 and the loop ends when U1 = Uc1.
while  U1[c] <= U_c1:
	eta11 = eta1[c] + h				# eta_{i+1} = eta_i + h where h is the step size.	
	eta1.append(eta11)				# Appends the eta value in to the array.

	r11 = eta11**(1/lamda) 				# Radius from  eta = t*r^(-lambda).
	r1.append(r11)					# Appends the radius in to the array.
	
	#f1(U1[c],C21[c],P1[c],eta1[c])			# Calls the function with the updated variable values.
	rk41(U1[c],C21[c],P1[c],eta1[c])
	
	P11 = P1[c] + zP1				# Updating P1. 
	P1.append(P11)					# Appends P2 in to the array.

	U11 = U1[c] + zU1				# Updating U1.			
	U1.append(U11)					# Appends the U2 in to the array.

	C211 = C21[c] + zC21				# Updating C^2
	C21.append(C211)				# Appends the C^2 in to the array.
		
	u11 = U11*(1/r11)				# Calculates physical variable u (eq 8.6). t is set to 1.
	u1.insert(0,u11)				# Appends the u1 in to the array.
	 
	p11 = ((1/r11)**(2-s))*P11			# Calculates physical variable p (eq 8.8). t is set to 1
	p1.insert(0,p11)				# Appends the p1 in to the array.

	rho11 = ((1/r11)**(-s))*gamma*(P11/C211)	# Calculates physical variable rho (eq 8.7). t is set to 1
	rho1.insert(0,rho11)				# Appends the rho1 in to the array.

	c += 1



#***********************************************************************************************************************************************************************#
#																					#
# Matching the Chevalier solutions (1982) with the Parker (1963) Solutions.												#
#																					#
#***********************************************************************************************************************************************************************#

# Pressure should be continuous at the contact discontinuity. This Yields the value of A given in Chevalier (1982) eq 17.
 
A = (P1[0]/P1[len(U1)-1])*(P2[len(U2)-1]/P2[0])*(((3- s)/float(n -3))**2)

# alpha is given as P2/P1 or (1/A)*((lamda-1)**2)
alpha = (1/A)*((lamda-1)**2)

# The relative values of the physical quantities at the two shock waves. Eqs 18 - 20 in Chevalier (1982)

rho20 = alpha*(r1[len(U1)-1]**s)*(R2[0]**(-n))*(((n-3)/float(3-s))**2)
p20 = alpha*(r1[len(U1)-1]**(-(2-s)))*(R2[0]**(-(n-2)))
u20 = (1/r1[len(U1)-1])*(R2[0])*(U2[0]/U1[0])

# Defining arrays to normalize the two solutions
Finalp1, Finalp2, Finalu1, Finalu2, Finalrho1, Finalrho2  = ([]for i in range(6)) 

# Parker Solutions
c = 0							# Counter to extact each element from the arrays
while c < len(U1):
	Finalp11 = (p1[c]/p1[len(U1)-1])		# Normalizing p1 
	Finalp1.append(Finalp11)			# Appending p1 to arrays
	Finalu11 = (u1[c]/u1[len(U1)-1])		# Normalizing u1 
	Finalu1.append(Finalu11)			# Appending u1 to arrays
	Finalrho11 = (rho1[c]/rho1[len(U1)-1])		# Normalizingrho1
	Finalrho1.append(Finalrho11)			# Appending rho1 to arrays
	c+=1

# Chevalier Solutions
c=0							# Counter to extact each element from the arrays
while c < len(U2):
	Finalp21 = p2[c]*Finalp1[0]/p2[len(U2)-1]	# matching p2 to p1 at the contact discontinuity.
	Finalp2.append(Finalp21)			# Appends P2 to array
	Finalu21 = u2[c]*Finalu1[0]/u2[len(U2)-1]	# matching u2 to u1 at the contact discontinuity.
	Finalu2.append(Finalu21)			# Appends u2 to array
	Finalrho21 = rho2[c]*rho20/rho2[0]		# rho2 is scaled using e1 18 in Chevalier (1982)
	Finalrho2.append(Finalrho21)			# Appends rho2 to array
	c+=1

# Combining the two solutions to get the final arrays 	
combp = Finalp2 + Finalp1 				# Array of the p values
combu = Finalu2 + Finalu1				# Array of the u values		
combrho = Finalrho2 + Finalrho1				# Array of the rho values
radius = R2 + r1					# Array of the radii values
eta = eta2 + eta1

# Ratio of the masses as given in Chevalier (1982) eq 22
M2 = alpha*(r1[len(U1)-1]**(-(3-s)))*(R2[0]**(-(n-3)))*((n- 3)/float(3 - s))

#***********************************************************************************************************************************************************************#
#																					#
# writing all the values in to a file                          														#
#																					#
#***********************************************************************************************************************************************************************#

e = 0
f = open("Results.txt","w+")
while e < len(combp):
	f.write("%5.11f %5.11f %5.11f %5.11f %5.11f\n" %(eta[e], radius[e], combu[e], combp[e], combrho[e]))
	e +=1
f.close()

# Prints the values as needed in Chevalier (1982) Table 1.
print(f"{'R₁/R𝑐':^8} {'R₂/R𝑐':^8} {'A':^8} {'ρ₂/ρ₁':^12} {'P₂/P₁':^12} {'u₂/u₁':^10} {'M₂/M₁':^8}")
print(f"{r1[len(U1)-1]:^8.4g} {R2[0]:^8.4g} {A:^8.4g} {Finalrho2[0]:^12.4g} {Finalp2[0]:^12.4g} {Finalu2[0]:^10.4g} {M2:^8.4g}")


#***********************************************************************************************************************************************************************#
#																					#
# Plot physical u,p and rho                              														#
#																					#
#***********************************************************************************************************************************************************************#

# Determine min and max radius
Rmin = min(radius)
Rmax = max(radius)

# Extend x-axis by 5% on each side
x_margin = 0.05 * (Rmax - Rmin)
x_start = Rmin - x_margin
x_end = Rmax + x_margin

# Plotting
plt.figure(figsize=(5,8))
plt.plot(radius, combrho, 'r', label='Density ρ')
plt.plot(radius, combu, 'b', label='Velocity u')
plt.plot(radius, combp, 'lime', label='Pressure p')
plt.yscale('log')
plt.xlabel("Radius (R/Rc)")
plt.title(f"Chevalier-Parker Solutions (n={n:.0f} s={s:.0f})")
plt.legend()

# Add vertical lines for min and max R
plt.axvline(Rmin, color='k', linestyle='--', label='Min R/Rc')
plt.axvline(Rmax, color='m', linestyle='--', label='Max R/Rc')

# Set x-axis limits
plt.xlim([x_start, x_end])

plt.show()
