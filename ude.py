#file for the UDE equation


#VARIABLES"
#constants
K_s = 1.0 #in mM, representing half saturation constant
K_i = 1.0 #constant that sets how senstive the model is to inhibitory metabolite accumulation
K_u = 1.0 #constant that controls perturbation senstivity
d_x = 1.0 #the constant decay/death rate of the microbe population
Y_xs = 0.06453 #biomass yield coefficient, indicaitng amount of nutrietns that yeilds an amount of bacteria
k_d = 0.01 #decay rate constant







#Biomass Differential Equation
def biomass_DE(S, I, u, X):

    #equation terms:
    r_max = 0.629 #for now this will be a constant value, and this value is calculated in my notes
    monod_nutrient_term = S / (K_s + S)
    inhibitor_brake = 1 / (1 + (I / K_i))
    perturbation_brake = 1 / (1 + (K_u * u))
    decay_term = d_x * X

    return (r_max * monod_nutrient_term * inhibitor_brake * perturbation_brake * X) - decay_term

def nutrient_DE(S, I, u, X):

     #equation terms:
    r_max = 0.629 #for now this will be a constant value, and this value is calculated in my notes
    monod_nutrient_term = S / (K_s + S)
    inhibitor_brake = 1 / (1 + (I / K_i))
    perturbation_brake = 1 / (1 + (K_u * u))
    biomass_yield_coefficient = -(1 / (Y_xs))

    return (biomass_yield_coefficient * r_max * monod_nutrient_term * inhibitor_brake * perturbation_brake * X)

def inhibitory_metabolite_DE(S, I, X):
     #equation terms:
    r_max = 0.629 #for now this will be a constant value, and this value is calculated in my notes
    monod_nutrient_term = S / (K_s + S)
    a = 0.05

    return (a * r_max * (monod_nutrient_term * X)) - (k_d * I)

