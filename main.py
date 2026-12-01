# %% Setting Global Constants and Deterministic Functions
# Imports
import re
import math
from itertools import product, islice
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D 
from matplotlib.patches import Rectangle 
from functools import lru_cache
import scipy.stats as stats
import simpy
import time
import warnings

# Global Constants
STUB_LOSS = 2 / 14
BACKING_RING_EFF = 0.95
SAW_MIN_EFF = 0.99
SAW_MAX_EFF = 0.99
SAW_MIN_SLAG_COEF = 1
SAW_MAX_SLAG_COEF = 1.1
SMAW_MIN_EFF = 0.6
SMAW_MAX_EFF = 0.65
SMAW_MIN_SLAG_COEF = 1 - SMAW_MAX_EFF - STUB_LOSS
SMAW_MAX_SLAG_COEF = 1 - SMAW_MIN_EFF - STUB_LOSS
STEEL_DENSITY = 0.284          # lb / in^3
SAW_MIN_WELD_RATE = 12         # lb/hr
SAW_MAX_WELD_RATE = 25         # lb/hr
SMAW_MIN_WELD_RATE = 2         # lb/hr
SMAW_MAX_WELD_RATE = 4         # lb/hr
VESSEL_TYPES = ["Evaporator", "Condenser"]
FILLS = [0.65, 0.75, 0.85, 0.95]
TUBE_OD = 0.75
MAX_CYCLES = 20
TUBESHEET_THICK = 1.625
N_VESSELS = 500
N_GOF = 1000
REPLICATIONS = 20
SCENARIOS = {"None": {1: False,  # Inspection scenarios to run through.
                      2: False,
                      34: False},
            "Station 1": {1: True,
                          2: False,
                          34: False},
            "Station 2": {1: False,
                          2: True,
                          34: False},
            "Station 3 & 4": {1: False,
                              2: False,
                              34: True},
            "Station 1 & 2": {1: True,
                              2: True,
                              34: False},
            "Station 1, 3 & 4": {1: True,
                                 2: False,
                                 34: True},
            "Station 2, 3 & 4": {1: False,
                                 2: True,
                                 34: True},
            "All": {1: True,
                    2: True,
                    34: True},
                }
SCENARIO_ORDERING = ["None", "Station 1", "Station 2", "Station 1 & 2", "Station 3 & 4", "Station 1, 3 & 4", "Station 2, 3 & 4", "All"]
RESOURCE_ORDERING = ["s1", "s2", "s3", "s4", "flush_rigs", "inspectors"]
ALPHA = 0.05
PHI_THRESHOLD = 0.0001 # Threshold for escaped debris that causes a field failure.
SIMULATION_LENGTH = 2000 # Hours of simulation
WARMUP_PERIOD = 50 # Drop the first 50 vessels for the warmup period.

def prob_of_detection(phi: float, alpha: float, beta: float, p_max: float) -> float:
    """
    Calculate the probability of detection using a log-logistic-type model.

    Parameters:
        phi    : Flaw size (signal input)
        alpha  : Scale parameter (flaw size at p_max/2, for beta-shape)
        beta   : Shape parameter
        p_max  : Maximum probability of detection

    Returns:
        Probability of detection = p_max * (phi^beta / (alpha^beta + phi^beta))
    """
    return p_max * ((phi ** beta) / ((alpha ** beta) + (phi ** beta)))

def get_shell_thick(shell_id: float) -> float:
    """
    Return the shell thickness based on the shell inside diameter.

    Thresholds (inclusive upper bounds):
        shell_id <= 25.25  -> 0.25
        shell_id <= 33.25  -> 0.375
        shell_id <= 48     -> 0.5
        shell_id <= 68     -> 0.625
        otherwise          -> 0.75
    """
    if shell_id <= 25.25:
        return 0.25
    elif shell_id <= 33.25:
        return 0.375
    elif shell_id <= 48:
        return 0.5
    elif shell_id <= 68:
        return 0.625
    else:
        return 0.75

def station_1_slag(
    
    shell_id: float,
    shell_length: float,
    output_choice: int = 0,
    SAW_min_eff: float = SAW_MIN_EFF,
    SAW_max_eff: float = SAW_MAX_EFF,
    SAW_min_slag_coef: float = SAW_MIN_SLAG_COEF,
    SAW_max_slag_coef: float = SAW_MAX_SLAG_COEF,
    steel_density: float = STEEL_DENSITY,
) -> float:
    """
    Calculates the slag quantity for Station 1 (longitudinal welding and
    small couplings).

    output_choice:
        -1 -> minimum slag
         0 -> average slag (default)
         1 -> maximum slag
        any other value -> average slag
    """
    shell_thick = get_shell_thick(shell_id)

    # Root gap depends on shell diameter
    if shell_thick < 0.5:
        root_gap = 0.0625
    else:
        root_gap = 0.125

    weld_area = root_gap * (0.5 * shell_thick + 0.0625)
    total_weld_mass = weld_area * shell_length * steel_density

    min_slag = (total_weld_mass / SAW_max_eff) * SAW_min_slag_coef / steel_density
    max_slag = (total_weld_mass / SAW_min_eff) * SAW_max_slag_coef / steel_density
    avg_slag = (min_slag + max_slag) / 2

    coupling = coupling_slag(shell_thick, output_choice)

    if output_choice == 0:
        return avg_slag + coupling
    elif output_choice == -1:
        return min_slag + coupling
    elif output_choice == 1:
        return max_slag + coupling
    else:
        return avg_slag + coupling
    
def coupling_slag(shell_thick, output_choice=0, SMAW_min_eff=SMAW_MIN_EFF, SMAW_max_eff=SMAW_MAX_EFF,
                   SMAW_min_slag_coef=SMAW_MIN_SLAG_COEF, SMAW_max_slag_coef=SMAW_MAX_SLAG_COEF,
                   steel_density=STEEL_DENSITY):

    couplingDict = {}
    pi = math.pi

    minTotalSlag = 0
    maxTotalSlag = 0
    avgTotalSlag = 0

    # tempArray arguments are as follows: tempArray(Coupling OD, Weld Type, Fillet Size, Root Gap, Root Face)

    # Pressure Sensor
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (0.75, tempWeldString, 0.1875, 0.0625, 0.0625)
    couplingDict["Pressure Sensor"] = tempArray

    # Relief Valve
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Double Fillet"

    tempArray = (2.25, tempWeldString, 0.3125, 0.0625, 0.0625)
    couplingDict["Relief Valve"] = tempArray

    # Sight Glass
    if shell_thick <= 0.375:
        tempWeldString = "Single Bevel Groove w/ Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (2.875, tempWeldString, 0.375, 0.0625, 0.0625)
    couplingDict["Sight Glass"] = tempArray

    # Drain
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1.75, tempWeldString, 0.3125, 0.0625, 0.0625)
    couplingDict["Drain"] = tempArray

    # Transfer
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1.25, tempWeldString, 0.25, 0.0625, 0.0625)
    couplingDict["Transfer"] = tempArray

    # Motor/Oil Cooling
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1, tempWeldString, 0.25, 0.0625, 0.0625)
    couplingDict["Motor/Oil Cooling"] = tempArray

    for item in couplingDict.values():

        if item[1] == "Single Bevel Groove w/ Fillet":
            weldArea = item[3] * item[4]
        else:
            weldArea = item[2] ** 2 / 2

        totalWeldMass = weldArea * (2 * pi * item[0] / 2) * steel_density

        minTotalSlag = minTotalSlag + (totalWeldMass / SMAW_max_eff) * SMAW_min_slag_coef / steel_density
        maxTotalSlag = maxTotalSlag + (totalWeldMass / SMAW_min_eff) * SMAW_max_slag_coef / steel_density
        avgTotalSlag = (minTotalSlag + maxTotalSlag) / 2

    if output_choice == 0:
        return avgTotalSlag
    elif output_choice == -1:
        return minTotalSlag
    elif output_choice == 1:
        return maxTotalSlag
    else:
        return avgTotalSlag
    
def station_2_slag(shell_ID, output_choice=0, SAW_min_eff=SAW_MIN_EFF, SAW_max_eff=SAW_MAX_EFF,
                    SAW_min_slag_coef=SAW_MIN_SLAG_COEF, SAW_max_slag_coef=SAW_MAX_SLAG_COEF,
                    steel_density=STEEL_DENSITY, backingRingEff=BACKING_RING_EFF):

    # Station 2 is one tubesheet weld and tube insertion. Tube debris is a separate function.
    
    pi = math.pi

    shell_thick = get_shell_thick(shell_ID)

    if shell_thick < 0.5:
        rootGap = 0.0625
    else:
        rootGap = 0.125

    if shell_ID < 48:
        rootFace = 0.09375
    else:
        rootFace = 0.15625

    weldArea = rootGap * rootFace
    totalWeldMass = weldArea * (2 * pi * (shell_ID + 2 * shell_thick) / 2) * steel_density
    minSlag = (totalWeldMass / SAW_max_eff) * SAW_min_slag_coef / steel_density * (1 - backingRingEff)
    maxSlag = (totalWeldMass / SAW_min_eff) * SAW_max_slag_coef / steel_density * (1 - backingRingEff)
    avgSlag = (minSlag + maxSlag) / 2

    if output_choice == 0:
        return avgSlag
    elif output_choice == -1:
        return minSlag
    elif output_choice == 1:
        return maxSlag
    else:
        return avgSlag

def station_3_slag(shell_ID, shell_length, vessel_type, large_nozzle_dict, suction_to_discharge_dict, output_choice=0,
                    SMAW_min_eff=SMAW_MIN_EFF, SMAW_max_eff=SMAW_MAX_EFF,
                    SMAW_min_slag_coef=SMAW_MIN_SLAG_COEF, SMAW_max_slag_coef=SMAW_MAX_SLAG_COEF,
                    steel_density=STEEL_DENSITY):

    # Station 3 is all large nozzle welding and installation of the second tubesheet.

    shell_thick = get_shell_thick(shell_ID)

    # rootGap and rootFace are consistent between all nozzles.
    rootGap = 0.0625
    rootFace = 0.0625

    pi = math.pi

    minTotalSlag = 0
    maxTotalSlag = 0
    avgTotalSlag = 0

    tempLengthAndIDTuple = (shell_ID, shell_length)

    if tempLengthAndIDTuple not in large_nozzle_dict:
        raise ValueError(f"Nozzle configuration not found for shell ID {shell_ID} and length {shell_length}.")

    largeNozzleArray = large_nozzle_dict[tempLengthAndIDTuple]

    # Hot gas nozzle.
    if largeNozzleArray[0] < 3.5:
        tempWeldString = "Single Bevel Groove w/ Fillet"
    else:
        tempWeldString = "Double Fillet"

    if largeNozzleArray[0] < 4.5:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = rootGap * rootFace
    else:
        weldArea = filletSize ** 2 / 2

    totalWeldMass = weldArea * (2 * pi * (largeNozzleArray[0] / 2)) * steel_density
    minTotalSlag = minTotalSlag + (totalWeldMass / SMAW_max_eff) * SMAW_min_slag_coef / steel_density
    maxTotalSlag = maxTotalSlag + (totalWeldMass / SMAW_min_eff) * SMAW_max_slag_coef / steel_density
    avgTotalSlag = (minTotalSlag + maxTotalSlag) / 2

    # Liquid line nozzle.
    tempWeldString = "Single Bevel Groove w/ Fillet"
    if largeNozzleArray[1] < 6.625:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = rootGap * rootFace
    else:
        weldArea = filletSize ** 2 / 2

    totalWeldMass = weldArea * (2 * pi * (largeNozzleArray[1] / 2)) * steel_density
    minTotalSlag = minTotalSlag + (totalWeldMass / SMAW_max_eff) * SMAW_min_slag_coef / steel_density
    maxTotalSlag = maxTotalSlag + (totalWeldMass / SMAW_min_eff) * SMAW_max_slag_coef / steel_density
    avgTotalSlag = (minTotalSlag + maxTotalSlag) / 2

    # Suction or discharge nozzle.
    if vessel_type == "Condenser":
        governingNozzleOD = suction_to_discharge_dict[largeNozzleArray[2]]
    else:
        governingNozzleOD = largeNozzleArray[2]

    if governingNozzleOD == 14 or governingNozzleOD == 16:
        tempWeldString = "Double Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    if governingNozzleOD < 14:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = rootGap * rootFace
    else:
        weldArea = filletSize ** 2 / 2

    totalWeldMass = weldArea * (2 * pi * (governingNozzleOD / 2)) * steel_density
    minTotalSlag = minTotalSlag + (totalWeldMass / SMAW_max_eff) * SMAW_min_slag_coef / steel_density
    maxTotalSlag = maxTotalSlag + (totalWeldMass / SMAW_min_eff) * SMAW_max_slag_coef / steel_density
    avgTotalSlag = (minTotalSlag + maxTotalSlag) / 2

    tubesheetSlag = station_2_slag(shell_ID, output_choice)

    if output_choice == 0:
        return avgTotalSlag + tubesheetSlag
    elif output_choice == -1:
        return minTotalSlag + tubesheetSlag
    elif output_choice == 1:
        return maxTotalSlag + tubesheetSlag
    else:
        return avgTotalSlag + tubesheetSlag

def softmax(diameter_list, length_list, vessel_type_list, tube_count_list, heat_transfer_area_list,
            bin_list, shell_ID, shell_length, vessel_type, tube_count, heat_transfer_area,
            area_bin, beta_cap=-0.5, beta_fp=-1.5, beta_cost=-2.25):

    dataArrayUBound = -1

    for rowNum in range(len(diameter_list)):
        if bin_list[rowNum] == area_bin and vessel_type_list[rowNum] == vessel_type:
            dataArrayUBound = dataArrayUBound + 1

    if dataArrayUBound <= 0:
        return 1

    i = 0
    footprint = shell_ID * shell_length

    dataArray = [[0.0] * (dataArrayUBound + 1) for _ in range(3)]

    for rowNum in range(len(diameter_list)):
        if bin_list[rowNum] == area_bin and vessel_type_list[rowNum] == vessel_type:
            dataArray[0][i] = diameter_list[rowNum] * length_list[rowNum]      # Footprint proxy
            dataArray[1][i] = tube_count_list[rowNum]                           # Cost proxy
            dataArray[2][i] = heat_transfer_area_list[rowNum]                    # Capacity proxy
            i = i + 1

    # Normalize the data for the utility function
    maxUtil = -1e30
    sumExps = 0

    utils = [0.0] * (len(dataArray[0]))

    for i in range(len(dataArray[0])):

        # Normalize the footprint proxy.
        tempMin = min(dataArray[0])
        tempMax = max(dataArray[0])

        if tempMax - tempMin == 0:
            footprintNorm = 0
        else:
            footprintNorm = (dataArray[0][i] - tempMin) / (tempMax - tempMin)

        # Normalize the cost proxy.
        tempMin = min(dataArray[1])
        tempMax = max(dataArray[1])

        if tempMax - tempMin == 0:
            costNorm = 0
        else:
            costNorm = (dataArray[1][i] - tempMin) / (tempMax - tempMin)

        # Normalize the capacity proxy.
        tempMin = min(dataArray[2])
        tempMax = max(dataArray[2])
        tempAvg = sum(dataArray[2]) / len(dataArray[2])

        if tempMax - tempAvg == 0 and tempAvg - tempMin == 0:
            capacityNorm = 0
        else:
            capacityNorm = abs(dataArray[2][i] - tempAvg) / max(abs(tempMax - tempAvg), abs(tempAvg - tempMin))

        # Utility function based on Consumer Choice Theory.
        # beta values are unitless since parameters are min-max normalized. Typical scale is 0 to -3.0, with greater magnitude indicating importance.

        utils[i] = beta_cap * capacityNorm + beta_fp * footprintNorm + beta_cost * costNorm
        if utils[i] > maxUtil:
            maxUtil = utils[i]

    # For the SoftMax formula, calculate the numerator based on the inputs from the specific row.

    # Normalize the footprint proxy.
    tempMin = min(dataArray[0])
    tempMax = max(dataArray[0])

    if tempMax - tempMin == 0:
        footprintNorm = 0
    else:
        footprintNorm = (footprint - tempMin) / (tempMax - tempMin)

    # Normalize the cost proxy.
    tempMin = min(dataArray[1])
    tempMax = max(dataArray[1])

    if tempMax - tempMin == 0:
        costNorm = 0
    else:
        costNorm = (tube_count - tempMin) / (tempMax - tempMin)

    # Normalize the capacity proxy.
    tempMin = min(dataArray[2])
    tempMax = max(dataArray[2])
    tempAvg = sum(dataArray[2]) / len(dataArray[2])

    if tempMax - tempAvg == 0 and tempAvg - tempMin == 0:
        capacityNorm = 0
    else:
        capacityNorm = abs(heat_transfer_area - tempAvg) / max(abs(tempMax - tempAvg), abs(tempAvg - tempMin))

    # Utility function based on Consumer Choice Theory.
    # beta values are unitless since parameters are min-max normalized. Typical scale is 0 to -3.0, with greater magnitude indicating importance.

    util = beta_cap * capacityNorm + beta_fp * footprintNorm + beta_cost * costNorm
    expNumerator = math.exp(util - maxUtil)

    for i in range(len(utils)):
        sumExps = sumExps + math.exp(utils[i] - maxUtil)

    return expNumerator / sumExps

def station_1_weld_time(shell_ID, shell_length, output_choice=0,
                         SAW_min_weld_rate=SAW_MIN_WELD_RATE, SAW_max_weld_rate=SAW_MAX_WELD_RATE,
                         steel_density=STEEL_DENSITY):
  
    shell_thick = get_shell_thick(shell_ID)

    if shell_thick < 0.5:
        rootGap = 0.0625
    else:
        rootGap = 0.125

    pi = math.pi

    # Roller time
    rollerSpeed = 0.1  # in/s
    shellCircum = pi * (shell_ID + 2 * shell_thick)
    thicknessMultiplier = shell_thick / 0.25
    rollerTime = shellCircum / (rollerSpeed * 3600) * thicknessMultiplier

    weldArea = rootGap * (0.5 * shell_thick + 0.0625) * 2
    totalWeldMass = weldArea * shell_length * steel_density
    minTime = totalWeldMass / SAW_max_weld_rate + rollerTime
    maxTime = totalWeldMass / SAW_min_weld_rate + rollerTime
    avgTime = (minTime + maxTime) / 2

    couplingWeldTime = coupling_weld_time(shell_thick, output_choice)

    if output_choice == 0:
        return avgTime, couplingWeldTime
    elif output_choice == -1:
        return minTime, couplingWeldTime
    elif output_choice == 1:
        return maxTime, couplingWeldTime
    else:
        return avgTime, couplingWeldTime

def coupling_weld_time(shell_thick, output_choice=0, SMAW_min_weld_rate=SMAW_MIN_WELD_RATE,
                        SMAW_max_weld_rate=SMAW_MAX_WELD_RATE, steel_density=STEEL_DENSITY):

    pi = math.pi
    alpha = 45 * (pi / 180)  # radians

    minTotalTime = 0
    maxTotalTime = 0
    avgTotalTime = 0

    couplingDict = {}

    # tempArray arguments are as follows: tempArray(Coupling OD, Weld Type, Fillet Size, Root Gap, Root Face)

    # Pressure Sensor
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (0.75, tempWeldString, 0.1875, 0.0625, 0.0625)
    couplingDict["Pressure Sensor"] = tempArray

    # Relief Valve
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Double Fillet"

    tempArray = (2.25, tempWeldString, 0.3125, 0.0625, 0.0625)
    couplingDict["Relief Valve"] = tempArray

    # Sight Glass
    if shell_thick <= 0.375:
        tempWeldString = "Single Bevel Groove w/ Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (2.875, tempWeldString, 0.375, 0.0625, 0.0625)
    couplingDict["Sight Glass"] = tempArray

    # Drain
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1.75, tempWeldString, 0.3125, 0.0625, 0.0625)
    couplingDict["Drain"] = tempArray

    # Transfer
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1.25, tempWeldString, 0.25, 0.0625, 0.0625)
    couplingDict["Transfer"] = tempArray

    # Motor/Oil Cooling
    if shell_thick <= 0.375:
        tempWeldString = "Single Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    tempArray = (1, tempWeldString, 0.25, 0.0625, 0.0625)
    couplingDict["Motor/Oil Cooling"] = tempArray

    for item in couplingDict.values():

        if item[1] == "Single Bevel Groove w/ Fillet":
            weldArea = (item[3] * shell_thick) + (shell_thick - item[4]) ** 2 * math.tan(alpha / 2) + (item[2] ** 2) / 2
        else:
            weldArea = item[2] ** 2 / 2

        totalWeldMass = weldArea * (2 * pi * item[0] / 2) * steel_density

        minTotalTime = minTotalTime + (totalWeldMass / SMAW_max_weld_rate)
        maxTotalTime = maxTotalTime + (totalWeldMass / SMAW_min_weld_rate)
        avgTotalTime = (minTotalTime + maxTotalTime) / 2

    if output_choice == 0:
        return avgTotalTime
    elif output_choice == -1:
        return minTotalTime
    elif output_choice == 1:
        return maxTotalTime
    else:
        return avgTotalTime

def station_2_weld_time(shell_ID, output_choice=0, SAW_min_weld_rate=SAW_MIN_WELD_RATE, SAW_max_weld_rate=SAW_MAX_WELD_RATE,
                   steel_density=STEEL_DENSITY):

    shell_thick = get_shell_thick(shell_ID)

    if shell_thick < 0.5:
        rootGap = 0.0625
    else:
        rootGap = 0.125

    if shell_ID < 48:
        rootFace = 0.09375
    else:
        rootFace = 0.15625

    pi = math.pi
    alpha = 45 * (pi / 180)  # radians

    weldArea = (rootGap * shell_thick) + (shell_thick - rootFace) ** 2 * math.tan(alpha / 2) + (shell_thick ** 2) / 2
    totalWeldMass = weldArea * (2 * pi * (shell_ID + 2 * shell_thick) / 2) * steel_density
    minTime = totalWeldMass / SAW_max_weld_rate
    maxTime = totalWeldMass / SAW_min_weld_rate
    avgTime = (minTime + maxTime) / 2

    if output_choice == 0:
        return avgTime
    elif output_choice == -1:
        return minTime
    elif output_choice == 1:
        return maxTime
    else:
        return avgTime

def station_3_weld_time(shell_ID, shell_length, vessel_type, large_nozzle_dict, suction_to_discharge_dict, output_choice=0,
                         SMAW_min_weld_rate=SMAW_MIN_WELD_RATE, SMAW_max_weld_rate=SMAW_MAX_WELD_RATE,
                         steel_density=STEEL_DENSITY):

    # Station 3 is all large nozzle welding and installation of the second tubesheet.

    shell_thick = get_shell_thick(shell_ID)

    # rootGap and rootFace are consistent between all nozzles.
    rootGap = 0.0625
    rootFace = 0.0625

    pi = math.pi
    alpha = 45 * (pi / 180)  # radians

    minTotalTime = 0
    maxTotalTime = 0
    avgTotalTime = 0

    tempLengthAndIDTuple = (shell_ID, shell_length)

    if tempLengthAndIDTuple not in large_nozzle_dict:
        raise ValueError(f"Nozzle configuration not found for shell ID {shell_ID} and length {shell_length}.")

    largeNozzleArray = large_nozzle_dict[tempLengthAndIDTuple]

    # Hot gas nozzle.
    if largeNozzleArray[0] < 3.5:
        tempWeldString = "Single Bevel Groove w/ Fillet"
    else:
        tempWeldString = "Double Fillet"

    if largeNozzleArray[0] < 4.5:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = (rootGap * shell_thick) + (shell_thick - rootFace) ** 2 * math.tan(alpha / 2) + (filletSize ** 2) / 2
    else:
        weldArea = filletSize ** 2 / 2 * 2

    totalWeldMass = weldArea * (2 * pi * (largeNozzleArray[0] / 2)) * steel_density
    minTotalTime = minTotalTime + totalWeldMass / SMAW_max_weld_rate
    maxTotalTime = maxTotalTime + totalWeldMass / SMAW_min_weld_rate
    avgTotalTime = (minTotalTime + maxTotalTime) / 2

    # Liquid line nozzle.
    tempWeldString = "Single Bevel Groove w/ Fillet"
    if largeNozzleArray[1] < 6.625:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = (rootGap * shell_thick) + (shell_thick - rootFace) ** 2 * math.tan(alpha / 2) + (filletSize ** 2) / 2
    else:
        weldArea = filletSize ** 2 / 2 * 2

    totalWeldMass = weldArea * (2 * pi * (largeNozzleArray[1] / 2)) * steel_density
    minTotalTime = minTotalTime + totalWeldMass / SMAW_max_weld_rate
    maxTotalTime = maxTotalTime + totalWeldMass / SMAW_min_weld_rate
    avgTotalTime = (minTotalTime + maxTotalTime) / 2

    # Suction or discharge nozzle.
    if vessel_type == "Condenser":
        governingNozzleOD = suction_to_discharge_dict[largeNozzleArray[2]]
    else:
        governingNozzleOD = largeNozzleArray[2]

    if governingNozzleOD == 14 or governingNozzleOD == 16:
        tempWeldString = "Double Fillet"
    else:
        tempWeldString = "Single Bevel Groove w/ Fillet"

    if governingNozzleOD < 14:
        filletSize = 0.25
    else:
        filletSize = 0.375

    if tempWeldString == "Single Bevel Groove w/ Fillet":
        weldArea = (rootGap * shell_thick) + (shell_thick - rootFace) ** 2 * math.tan(alpha / 2) + (filletSize ** 2) / 2
    else:
        weldArea = filletSize ** 2 / 2 * 2

    totalWeldMass = weldArea * (2 * pi * (governingNozzleOD / 2)) * steel_density
    minTotalTime = minTotalTime + totalWeldMass / SMAW_max_weld_rate
    maxTotalTime = maxTotalTime + totalWeldMass / SMAW_min_weld_rate
    avgTotalTime = (minTotalTime + maxTotalTime) / 2

    tubesheetTime = station_2_weld_time(shell_ID, output_choice)

    if output_choice == 0:
        return avgTotalTime, tubesheetTime
    elif output_choice == -1:
        return minTotalTime, tubesheetTime
    elif output_choice == 1:
        return maxTotalTime, tubesheetTime
    else:
        return avgTotalTime, tubesheetTime

@lru_cache(maxsize=None)
def get_copper_debris(shell_length, tube_od=TUBE_OD, skippless_length = 168.0,
                     mu_k_finned=0.38, mu_k_skip=0.18, massPerFoot=0.31,
                     supportThick=0.375, tubesheetThick=TUBESHEET_THICK,
                     wearCoefficient=0.00001, indentationHardness=70):

    pi = math.pi
    tubeEndSkip = 2  # All tubes have a 2" skip at the end for tubesheet expansion.
    hardnessPsi = indentationHardness * 1422.3  # Approximate conversion for Vicker's Hardness to PSI for HX copper tubes.
    
    skippless = True if shell_length <= skippless_length else False

    if skippless:
        supportSpacing = 21
    else:
        supportSpacing = 42

    if skippless:
        skipLength = 0
    else:
        skipLength = 2

    if shell_length % supportSpacing > 0:
        numOfSupports = shell_length // supportSpacing + 1
        outerSupportSpacing = (shell_length % supportSpacing - tubesheetThick * 2 - supportThick) / 2
    else:
        numOfSupports = shell_length // supportSpacing - 1
        outerSupportSpacing = (shell_length - (supportSpacing * numOfSupports) - tubesheetThick * 2 - supportThick) / 2

    # Outline the skip positioning if a skipped design.
    if skippless:
        skipRanges = [[0, 0]]
    else:
        skipRanges = [None] * (numOfSupports + 1)
        for i in range(0, numOfSupports):
            r0 = (outerSupportSpacing + tubesheetThick + supportSpacing * i) - skipLength / 2
            r1 = (outerSupportSpacing + tubesheetThick + supportSpacing * i) + skipLength / 2
            skipRanges[i] = [r0, r1]
        skipRanges[numOfSupports] = [shell_length + 2, shell_length + 2]

    tubesheetContactArea = tube_od * pi * tubesheetThick
    volumetricWear = 0
    rangeTracker = 0
    totalInsertionDepth = tubesheetThick
    totalSupportContactArea = 0

    # The initial push into the tubesheet to the first support must be kept separate from the for loop given its slightly different nature.
    # Copper tube is assumed to be inserted the depth of the tubesheet.
    stepSize = 0.0625

    overhangLength = 0
    while True:

        if not skippless:
            if totalInsertionDepth > skipRanges[rangeTracker][1]:
                rangeTracker = rangeTracker + 1

        N_weight_ts = totalInsertionDepth / 12 * massPerFoot

        # All tube holes have a 45° chamfer, so the sag force is calculated as the vertical component of the normal force.
        N_sag = ((overhangLength ** 2 / 12 * massPerFoot) / 2) / (tubesheetThick / 12) * math.cos(45 * pi / 180)

        if (overhangLength <= tubeEndSkip - tubesheetThick) or \
           (totalInsertionDepth > skipRanges[rangeTracker][0] and totalInsertionDepth < skipRanges[rangeTracker][1]):
            pushForce = (N_weight_ts + N_sag) * mu_k_skip
        else:
            pushForce = (N_weight_ts + N_sag) * mu_k_finned

        volumetricWear = volumetricWear + wearCoefficient * (pushForce * totalInsertionDepth) / hardnessPsi

        if overhangLength == outerSupportSpacing:
            break

        totalInsertionDepth = totalInsertionDepth + stepSize

        overhangLength = overhangLength + stepSize
        if overhangLength > outerSupportSpacing:
            break

    for i in range(1, numOfSupports + 1):

        # The tube has not been inserted into the support at this point, a small code block is needed
        # to account for inserting through the thickness of the support.

        mu_k_support = mu_k_skip

        supportInsertionDepth = stepSize
        while supportInsertionDepth <= supportThick:

            totalInsertionDepth = totalInsertionDepth + stepSize

            if not skippless:
                if totalInsertionDepth > skipRanges[rangeTracker][1]:
                    rangeTracker = rangeTracker + 1

            # Calculate the forces from the tubesupport. The skipped end of the tube will be first
            totalSupportContactArea = totalSupportContactArea + stepSize * tube_od * pi

            # Calculate weight at the tubesheet, assumed an even distribution amongst supports.
            N_weight_ts = totalInsertionDepth / 12 * massPerFoot / (i + 1)

            # Since the weight is assumed equal at all supports, the weight at each support is equal to the N_weight_ts * numOfSupports
            N_weight_support = N_weight_ts * i

            # Determine coefficient of friction based on skip position at the tubesheet.
            if totalInsertionDepth > skipRanges[rangeTracker][0] and totalInsertionDepth < skipRanges[rangeTracker][1]:
                mu_k_tubesheet = mu_k_skip
            else:
                mu_k_tubesheet = mu_k_finned

            pushForce = N_weight_ts * mu_k_tubesheet + N_weight_support * mu_k_support

            volumetricWear = volumetricWear + wearCoefficient * (pushForce * totalInsertionDepth) / hardnessPsi

            supportInsertionDepth = supportInsertionDepth + stepSize

        if i == numOfSupports:
            governingSpacing = outerSupportSpacing
        else:
            governingSpacing = supportSpacing - supportThick

        overhangLength = stepSize
        while overhangLength <= governingSpacing:

            totalInsertionDepth = totalInsertionDepth + stepSize

            if not skippless:
                if totalInsertionDepth > skipRanges[rangeTracker][1]:
                    rangeTracker = rangeTracker + 1

            # Calculate weight at the tubesheet, assumed an even distribution amongst supports.
            N_weight_ts = totalInsertionDepth / 12 * massPerFoot / (i + 1)

            # Since the weight is assumed equal at all supports, the weight at each support is equal to the N_weight_ts * numOfSupports
            N_weight_support = N_weight_ts * i

            # Determine coefficient of friction based on skip position at the tubesheet.
            if totalInsertionDepth > skipRanges[rangeTracker][0] and totalInsertionDepth < skipRanges[rangeTracker][1]:
                mu_k_tubesheet = mu_k_skip
            else:
                mu_k_tubesheet = mu_k_finned

            # Calculate the force from the moment of the overhanging tube on the support. The same 45° chamfer is here as well.
            N_sag = ((overhangLength ** 2 / 12 * massPerFoot) / 2) / (supportThick / 12) * math.cos(45 * pi / 180)

            if (overhangLength <= tubeEndSkip - supportThick) or \
               (overhangLength > skipRanges[0][0] and overhangLength < skipRanges[0][1]):
                mu_k_support = mu_k_skip
            else:
                mu_k_support = mu_k_finned

            pushForce = N_weight_ts * mu_k_tubesheet + (N_weight_support + N_sag) * mu_k_support

            volumetricWear = volumetricWear + wearCoefficient * (pushForce * totalInsertionDepth) / hardnessPsi

            overhangLength = overhangLength + stepSize

    # The tube is inserted into the last tubesheet.

    mu_k_tubesheet = mu_k_skip
    skipOffset = tubesheetThick
    tubesheetInsertionDepth = 0

    tubesheetInsertionDepth = stepSize
    while tubesheetInsertionDepth <= tubesheetThick:

        totalInsertionDepth = totalInsertionDepth + stepSize
        if not skippless:
            skipOffset = skipOffset - stepSize
            if skipOffset > skipLength / 2:
                mu_k_support = mu_k_finned
            else:
                mu_k_support = mu_k_skip

        if not skippless:
            if totalInsertionDepth > skipRanges[rangeTracker][1]:
                rangeTracker = rangeTracker + 1

        # Calculate weight at the tubesheet, assumed an even distribution amongst supports.
        N_weight_ts = (totalInsertionDepth / 12 * massPerFoot / (numOfSupports + 2)) * 2

        # Since the weight is assumed equal at all supports, the weight at each support is equal to the N_weight_ts * numOfSupports
        N_weight_support = N_weight_ts * numOfSupports

        pushForce = N_weight_ts * mu_k_tubesheet + N_weight_support * mu_k_support

        volumetricWear = volumetricWear + wearCoefficient * (pushForce * totalInsertionDepth) / hardnessPsi

        tubesheetInsertionDepth = tubesheetInsertionDepth + stepSize

    return volumetricWear

def available_tube_area(shell_id, vessel_type):

    if vessel_type == "Evaporator":

        top_r = 0.3 * shell_id / 2
        bottom_r = 0.25 * shell_id / 2
        side_r = 0.25 * shell_id / 2
        part1 = (top_r + bottom_r) * side_r * 2

        theta = math.acos((shell_id / 2) * 0.5 / (shell_id / 2)) * 2
        part2 = 0.5 * (shell_id / 2) ** 2 * (theta - math.sin(theta))

        return part1 + part2

    else:

        top_theta = math.acos((shell_id / 2) * 0.6 / (shell_id / 2)) * 2
        bottom_theta = math.acos((shell_id / 2) * 0.4 / (shell_id / 2)) * 2
        top_segment = 0.5 * (shell_id / 2) ** 2 * (top_theta - math.sin(top_theta))
        bottom_segment = 0.5 * (shell_id / 2) ** 2 * (bottom_theta - math.sin(bottom_theta))

        result = math.pi * (shell_id / 2) ** 2 - top_segment - bottom_segment

        return result * (1 - shell_id / 100)

def num_of_tubes_used(available_tube_area, percentage_used, tube_od=TUBE_OD) -> int:
    single_tube_area = (tube_od/2)**2 * math.pi
    return int(np.floor(available_tube_area * percentage_used / single_tube_area))

def heat_transfer_area(shell_length, num_of_tubes, tube_od=TUBE_OD) -> float:
    single_tube_circumference = math.pi * tube_od
    return num_of_tubes * single_tube_circumference * shell_length

def sturges_bins(n):
    """Sturges' formula: k = log2(n) + 1."""
    k_raw = np.log2(n) + 1
    k     = int(np.ceil(k_raw)) # Adjusting from np.floor to np.ceil to round up.
    return k, k_raw

def phi(debris, shell_id, shell_length):
    """Calculate the phi value based on debris at a given station and the bottom 10% of the shell volume."""
    return debris / (math.pi * (shell_id / 2) ** 2 * shell_length * 0.1)

def station_2_alpha_multiplier(shell_id, available_tube_area, percentage_hx_area_used):
    b = (available_tube_area * percentage_hx_area_used) / (math.pi * (shell_id / 2) ** 2)
    return 1 / (1-b)

def station_3_alpha_multiplier(shell_id, available_tube_area, percentage_hx_area_used):
    b = (available_tube_area * percentage_hx_area_used) / (math.pi * (shell_id / 2) ** 2)
    return 1 / (1-b) * 2

# Create a dictionary of shell IDs and lengths to large nozzle sizes.

# vessel_combos format is "shell ID, shell length"
vessel_combos = [[25.25, 120], [25.25, 144], [29.25, 120], [29.25, 144], [29.25, 168], [33.25, 144], [33.25, 168], [39, 144], [39, 168], [39, 192], [44, 144], [44, 168], [44, 192], [48, 144],
                [48, 168], [48, 192], [56, 168], [56, 192], [56, 216], [60, 168], [60, 192], [60, 216], [64, 192], [64, 216], [68, 192], [68, 216]]

# Each array in nozzle array is (Hot Gas OD, Liquid Line OD, Suction or Discharge OD)
nozzleArrays = [(2.375, 2.375, 10.75), (2.375, 2.375, 10.75), (2.375, 3.5, 10.75), (2.375, 3.5, 10.75), (2.375, 3.5, 12.75), (2.375, 3.5, 12.75),
                    (2.375, 3.5, 14), (3.5, 4.5, 14), (3.5, 4.5, 14), (3.5, 4.5, 16), (3.5, 6.625, 14), (3.5, 6.625, 16), (3.5, 6.625, 16),
                    (4.5, 6.625, 16), (4.5, 6.625, 16), (4.5, 6.625, 18), (5.563, 8.625, 16), (5.563, 8.625, 18), (5.563, 8.625, 18), (6.625, 8.625, 18),
                    (6.625, 8.625, 20), (6.625, 8.625, 20), (6.625, 10.75, 20), (6.625, 10.75, 24), (6.625, 10.75, 24), (6.625, 10.75, 24)]

# Create dictionary for suction to discharge pairings.
suction_nozzles = [10.75, 12.75, 14, 16, 18, 20, 24]
discharge_nozzles = [8.625, 8.625, 10.75, 12, 14, 16, 18]

suction_to_discharge_dict = dict((zip(suction_nozzles, discharge_nozzles)))

vessel_combos = [tuple(x) for x in vessel_combos]
large_nozzle_dict = dict(zip(vessel_combos, nozzleArrays))

# Parameters to sweep.
# "role" indicates whether a parameter is swept, sampled, or fixed.
# "swept" is a fixed but uncertain value.
# "sampled" is a per-event random variable. Will use the triangular distribution to sample values.
# "fixed" is a parameter with no variability or stochasticity.

PARAMS = {
    "s1_cleaning_factor": dict(min=0.9, max=1.0, mode=0.98, role="swept"), # Station 1 cleaning factor, dimensionless.
    "s2_cleaning_factor": dict(min=0.4, max=1.0, mode=0.55, role="swept"), # Station 2 cleaning factor, dimensionless.
    "s3_cleaning_factor": dict(min=0.0, max=0.0, mode=0.0, role="fixed"), # Station 3 cleaning factor, dimensionless.
    "s4_cleaning_factor": dict(min=0.98, max=1.0, mode=0.995, role="swept"), # Station 4 cleaning factor, dimensionless.
    "s1_rework_time": dict(min=0.16667, max=0.75, mode=0.25, role="sampled", distribution="triangular"), # Station 1 rework time, hours.
    "s2_rework_time": dict(min=0.5, max=1.5, mode=0.75, role="sampled", distribution="triangular"), # Station 2 rework time, hours.
    "s3_rework_time": dict(min=0.0, max=0.0, mode=0.0, role="fixed"), # Station 3 rework time, hours.
    "s4_rework_time": dict(min=12.0, max=36.0, mode=16.0, role="sampled", distribution="triangular"), # Station 4 rework time, hours.
    "workmanship_quality": dict(min=0.95, max=1.15, mode=1.0, role="sampled", distribution="triangular"), # Workmanship quality factor, dimensionless. Lower is better, (shorter times, less debris).
    "debris_detection_rate": dict(min=0.7, max=0.85, mode=0.8, role="swept"), # Debris detection rate (percentage chance of finding debris), dimensionless.
    "debris_ratio_alpha_median": dict(min=0.00001, max=0.0001, mode=0.00005, role="swept"), # Median debris ratio that can be detected by an inspector when the detection reaches about 1/2 of pMax (alpha in POD function).
    "debris_detection_beta": dict(min=0.9, max=1.1, mode=1.0, role="swept"), # Rate at which detection increases around the median debris ratio (beta in POD function).
    "vessel_arrival_rate": dict(min=2.235099338, max=2.731788079, mode=2.483443709, role="swept", distribution="exponential"), # Average arrival rate of vessels to the station (vessel/hour), for the entire plant.
    "s4_processing_time": dict(min=2.0, max=5.0, mode=2.5, role="sampled", distribution="triangular"), # Manufacturing process time at station 4 (hours): waterbox & closure install, pressure test. Pressure tests can take up to 4 hours if leaks are found.
    "s1_breakdown_rate": dict(min=2.06954E-05, max=4.13907E-05, mode=3.44923E-05, role="swept", distribution="exponential"), # Rate of failure from the roller at station 1 (breakdown/hour). Failures are rare, maintenance is more likely, ranging every 5 to 10 years.
    "s1_repair_time": dict(min=16.0, max=160.0, mode=48.0, role="sampled", distribution="triangular"), # How long it takes to repair the roller at station 1 (hours). Rollers can be down anywhere from one day to two weeks depending on maintenance.
    "s1_inspection_time": dict(min=0.166666667, max=0.333333333, mode=0.25, role="sampled", distribution="triangular"), # How long it takes to inspect the vessel at station 1 (hours): quick visual inspection of the empty shell.
    "s2_inspection_time": dict(min=1.0, max=2.0, mode=1.5, role="sampled", distribution="triangular"), # How long it takes to inspect the vessel at station 2 (hours): boroscope inspection through couplings and one end of the tubesheet.
    "s34_inspection_time": dict(min=3.0, max=5.0, mode=3.75, role="sampled", distribution="triangular"), # How long it takes to inspect the vessel at station 3 or 4 (hours): boroscope inspection through couplings and one end of the tubesheet.
    "evap_share": dict(min=0.5, max=1.0, mode=0.8, role="swept"), # Percentage share of evaporators to condensers coming down the line.
    "tube_insertion_speed": dict(min=11.0, max=12.5, mode=12.0, role="swept"), # Speed at which tubes are inserted into the shell (inches per second).
    "num_welders": dict(min=1.0, max=3.0, mode=2.0, role="swept"), # Number of welders for a given welding task. Manually welding only, does not impact automated welding or tubesheet welding (only one operator).
    "num_tube_inserters": dict(min=1.0, max=6.0, mode=2.0, role="swept") # Number of operators inserting tubes into the vessel.
}
# %% Building the dataframe of all possible vessel combinations and their associated parameters.
skeleton_data = product(vessel_combos, VESSEL_TYPES, FILLS)
df = pd.DataFrame({'catalog_data': skeleton_data})

df[["Tuple", "Vessel Type", "% Tube Area Used"]] = pd.DataFrame(df["catalog_data"].tolist(), index=df.index)
df[["Shell Diameter", "Shell Length"]] = pd.DataFrame(df["Tuple"].tolist(), index=df.index)
df = df.drop(columns=["catalog_data", "Tuple"], inplace=False)
df = df[["Shell Diameter", "Shell Length", "Vessel Type", "% Tube Area Used"]]

df["Available Tube Area"] = df.apply(lambda row: available_tube_area(row["Shell Diameter"], row["Vessel Type"]), axis=1)
df["Tube Count"] = df.apply(lambda row: num_of_tubes_used(row["Available Tube Area"], row["% Tube Area Used"]), axis=1)
df["Copper Debris"] = df.apply(lambda row: get_copper_debris(row["Shell Length"]) * row["Tube Count"], axis=1)
df["Station 1 Slag"] = df.apply(lambda row: station_1_slag(row["Shell Diameter"], row["Shell Length"], output_choice=0), axis=1)
df["Station 2 Slag"] = df.apply(lambda row: station_2_slag(row["Shell Diameter"], output_choice=0), axis=1)
df["Station 3 Slag"] = df.apply(lambda row: station_3_slag(row["Shell Diameter"], row["Shell Length"], row["Vessel Type"], large_nozzle_dict, suction_to_discharge_dict, output_choice=0), axis=1)
df["Phi - Station 1"] = df.apply(lambda row: phi(row["Station 1 Slag"], row["Shell Diameter"], row["Shell Length"]), axis=1)
df["Phi - Station 2"] = df.apply(lambda row: phi(row["Station 2 Slag"] + row["Copper Debris"], row["Shell Diameter"], row["Shell Length"]), axis=1)
df["Phi - Station 3"] = df.apply(lambda row: phi(row["Station 3 Slag"], row["Shell Diameter"], row["Shell Length"]), axis=1)
df["Heat Transfer Area"] = df.apply(lambda row: heat_transfer_area(row["Shell Length"], row["Tube Count"]), axis=1)
df["Station 2 Alpha Multiplier"] = df.apply(lambda row: station_2_alpha_multiplier(row["Shell Diameter"], row["Available Tube Area"], row["% Tube Area Used"]), axis=1)
df["Station 3 Alpha Multiplier"] = df.apply(lambda row: station_3_alpha_multiplier(row["Shell Diameter"], row["Available Tube Area"], row["% Tube Area Used"]), axis=1)

df_evap = df[df["Vessel Type"] == "Evaporator"]
df_cond = df[df["Vessel Type"] == "Condenser"]

evap_bins, _ = sturges_bins(len(df_evap))
cond_bins, _ = sturges_bins(len(df_cond))

min_evap, max_evap = df_evap['Heat Transfer Area'].min(), df_evap['Heat Transfer Area'].max()
min_cond, max_cond = df_cond['Heat Transfer Area'].min(), df_cond['Heat Transfer Area'].max()

evap_bin_edges = np.linspace(min_evap, max_evap, evap_bins + 1)
cond_bin_edges = np.linspace(min_cond, max_cond, cond_bins + 1)

df["Bin"] = None
evap_mask = df["Vessel Type"] == "Evaporator"
cond_mask = df["Vessel Type"] == "Condenser"

df.loc[evap_mask, "Bin"] = pd.cut(df.loc[evap_mask, "Heat Transfer Area"], bins=evap_bin_edges, labels=False, include_lowest=True)
df.loc[cond_mask, "Bin"] = pd.cut(df.loc[cond_mask, "Heat Transfer Area"], bins=cond_bin_edges, labels=False, include_lowest=True)

df.loc[evap_mask, "Bin Probability"] = df["Bin"].map(df.loc[evap_mask, "Bin"].value_counts() / len(df_evap))
df.loc[cond_mask, "Bin Probability"] = df["Bin"].map(df.loc[cond_mask, "Bin"].value_counts() / len(df_cond))

df["Softmax"] = df.apply(lambda row: softmax(df["Shell Diameter"].tolist(), df["Shell Length"].tolist(), df["Vessel Type"].tolist(), df["Tube Count"].tolist(), df["Heat Transfer Area"].tolist(),
                  df["Bin"].tolist(), row["Shell Diameter"], row["Shell Length"], row["Vessel Type"], row["Tube Count"], row["Heat Transfer Area"], row["Bin"]), axis=1)

df["Probability Weight"] = df.apply(lambda row: row["Softmax"] * row["Bin Probability"], axis=1)

# df.to_csv("skeleton_data.csv", index=False)
# %% Functions for the Engine and SimPy model.

def tri(rng, p): # the PARAMS dict that is min/max/mode. NumPy expects left, mode, right for the triangular distribution.
    if not (p["min"] <= p["mode"] <= p["max"]):
        raise ValueError(f"Invalid triangular bounds: Must satisfy min ({p["min"]}) <= mode ({p["mode"]}) <= max ({p["max"]})")
    if p["min"] == p["max"]:
        return p["min"]
    return rng.triangular(p["min"], p["mode"], p["max"])

def child_seqs(s, n):
    """ The same children as s.spawn(n), but doesn't touch s."""
    return [np.random.SeedSequence(s.entropy, spawn_key=s.spawn_key + (i,)) for i in range(n)]

def make_replications(s, catalog, w_numpy, base, sampled, outage_mode="off"):
    # Calling 'spawn' will return different children each time, for both seed sequences it should be called in the seed loop for conistency in replications.
    vessel_ss, inspect_ss, arrival_ss, select_ss, breakdown_ss = child_seqs(s, 5) # separate streams by purpose.

    rng_vessel = np.random.default_rng(vessel_ss)
    rng_selection = np.random.default_rng(select_ss)
    rng_breakdown = np.random.default_rng(breakdown_ss)
    vessel_streams = inspect_ss.spawn(N_VESSELS)
    station_seqs = [c.spawn(3) for c in vessel_streams]

    batch = [[catalog[rng_vessel.choice(len(catalog), p=w_numpy)],[tri(rng_vessel, PARAMS["workmanship_quality"]) for _ in range(4)],
            [rng_selection.random() for _ in range(4)], tri(rng_vessel, sampled["s4_processing_time"])] for _ in range(N_VESSELS)]
    
    unit_interarrival_times = np.random.default_rng(arrival_ss).exponential(scale=1.0, size=N_VESSELS) # Exponential with a rate of 1.
    interarrival_times = unit_interarrival_times / base["vessel_arrival_rate"] # Dividing the exponential array above by the rate makes the rate exponential.

    sched = make_outage_schedule(outage_mode, rng_breakdown, interarrival_times.sum(), base["s1_breakdown_rate"], sampled["s1_repair_time"])

    return dict(batch=batch, gaps=interarrival_times, station_seqs=station_seqs, outage_sched=sched)

def make_outage_schedule(mode, rng, horizon, rate, repair):
    """Function is set up to allow different modes for experiments."""
    lo, hi, mo, _, _ = repair.values()
    if mode == "off":                               # "off" schedules nothing.
        return []
    if mode == "forced":                            # "forced" will schedule a repair within the window of the arrival times.
        return [(rng.uniform(0.2 * horizon, 0.8 * horizon), rng.triangular(lo, mo, hi))]
    
    sched, t = [], 0.0                              # 'rate': exponential time to failure, then triangular repair   
    while True:                                     # In normal mode, schedule repairs until the breakdown rate lands outside of the horizon window.
        t += rng.exponential(1 / rate)
        if t > horizon:
            return sched
        repair_time = rng.triangular(lo, mo, hi)
        sched.append((t,repair_time)); t += repair_time

def vessel_durations(v, w_st, s4_t, large_nozzle_dict, suction_to_discharge_dict, base):
    
    durations = dict(s1=0.0, s2=0.0, s3=0.0, s4=0.0)

    # Process time durations
    long_weld_time, cplg_weld_time = station_1_weld_time(v["Shell Diameter"], v["Shell Length"])
    durations["s1"] += long_weld_time + cplg_weld_time / base["num_welders"] * w_st[0]
    durations["s2"] += station_2_weld_time(v["Shell Diameter"]) * w_st[1]
    durations["s2"] += (v["Shell Length"] / base["tube_insertion_speed"] / 3600) * v["Tube Count"] * w_st[1] * (1 / base["num_tube_inserters"]) # based on insertion speed of a single tube.
    nozzle_weld_time, tubesheet_weld_time = station_3_weld_time(v["Shell Diameter"], v["Shell Length"], v["Vessel Type"], large_nozzle_dict=large_nozzle_dict, suction_to_discharge_dict=suction_to_discharge_dict)
    durations["s3"] += tubesheet_weld_time + nozzle_weld_time / base["num_welders"] * w_st[2]
    durations["s3"] += (TUBESHEET_THICK / base["tube_insertion_speed"] / 3600) * v["Tube Count"] * w_st[2] * (1 / base["num_tube_inserters"]) # Inserting the rest of the tube into the second tubesheet.
    durations["s4"] += s4_t * w_st[3] # Closure and waterbox install, then pressure test lumped together.

    return durations

def add_and_clean(state, generated, clean=0.0):

    state["debris"] += generated
    state["debris"] *= 1 - clean

def checkpoint(state, rng, v, alpha, beta, p_max, insp_p, work_p, clean, rig_free=None):
    for _ in range(MAX_CYCLES):
        yield ("inspect", tri(rng, insp_p))

        if rng.random() >= prob_of_detection(phi(state["debris"], v["Shell Diameter"], v["Shell Length"]),alpha=alpha, beta=beta, p_max=p_max):
            return                                          # missed detection, moves on.
        if rig_free is not None and not rig_free():         # Station 4 area only
            state["deferred"] = True
            return                                          # Detected, but no rig was available so it is deferred to the assembly plant.
        state["debris"] *= 1 - clean
        yield("flush" if rig_free is not None else "rework", tri(rng, work_p))
        state["cycles"] += 1

def new_state():
    return dict(debris=0.0, inspect_hours=0.0, rework_hours=0.0, cycles=0, service_hours=0.0, flush_hours=0.0, inspections=0.0, deferred=False, s1_inspected=False, s2_inspected=False, s34_inspected=False)

def scale_fractions(flags, f):
    return {k: (1.0 if on else 0.0) * f for k, on in flags.items()}

def flatten_data(across_rep_results_list):
    flat_data = []
    for log in across_rep_results_list:
        for d in log:
            row = d.copy()
            flat_data.append(row)
    return flat_data

def flatten_dataframe(sim_results):
    
    flat_log = flatten_data(sim_results["logs"])
    flat_outcomes = flatten_data(sim_results["outcomes"])
    flat_outage = flatten_data(sim_results["outage_log"])
    flat_inspector = flatten_data(sim_results["inspector_log"])

    log_df = pd.DataFrame(flat_log)
    outcomes_df = pd.DataFrame(flat_outcomes)
    outage_df = pd.DataFrame(flat_outage)
    inspector_df = pd.DataFrame(flat_inspector)

    return log_df, outcomes_df, outage_df, inspector_df

def inspect_here(sel, fraction):
    return sel < fraction
# %% Build the engine for the debris, inspection and rework.

def station_1(v, w1, base, sampled, inspect_here, rng_inspect, duration, state):
    
    add_and_clean(state, v["Station 1 Slag"] * w1, base["s1_cleaning_factor"])
    state["service_hours"] += duration

    if inspect_here:
        alpha = base["debris_ratio_alpha_median"]
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s1_inspected"] = True

        for kind, h in checkpoint(state, rng_inspect, v, alpha, beta, p_max, sampled["s1_inspection_time"], sampled["s1_rework_time"], base["s1_cleaning_factor"]):
            state[f"{kind}_hours"] += h

    return state

def station_2(v, w2, base, sampled, inspect_here, rng_inspect, duration, state):
    
    s2_alpha_mult = v["Station 2 Alpha Multiplier"]
    add_and_clean(state, (v["Station 2 Slag"] + v["Copper Debris"]) * w2, base["s2_cleaning_factor"])
    state["service_hours"] += duration

    if inspect_here:
        alpha = base["debris_ratio_alpha_median"] * s2_alpha_mult
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s2_inspected"] = True

        for kind, h in checkpoint(state, rng_inspect, v, alpha, beta, p_max, sampled["s2_inspection_time"], sampled["s2_rework_time"], base["s2_cleaning_factor"]):
            state[f"{kind}_hours"] += h

    return state

def station_3_and_4(v, w3, s3_duration, s4_duration, base, sampled, inspect_here, rng_inspect, state):
    
    s3_alpha_mult = v["Station 3 Alpha Multiplier"]
    add_and_clean(state, v["Station 3 Slag"] * w3)
    state["service_hours"] += s3_duration

    if inspect_here:
        
        alpha = base["debris_ratio_alpha_median"] * s3_alpha_mult
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s34_inspected"] = True

        for kind, h in checkpoint(state, rng_inspect, v, alpha, beta, p_max, sampled["s34_inspection_time"], sampled["s4_rework_time"], base["s4_cleaning_factor"], rig_free=lambda: True):
            state[f"{kind}_hours"] += h

    state["service_hours"] += s4_duration

    return state

### GLOBAL INPUTS FOR BOTH ENGINE AND SIMPY ###

base = {k: v["mode"] for k, v in PARAMS.items() if v["role"] == "swept"} # Only include the parameters that are swept and not sampled.
sampled = {k: v for k, v in PARAMS.items() if "distribution" in v}

seeds = np.random.SeedSequence(12345).spawn(REPLICATIONS) # one stream per replication.
catalog = df.to_dict("records") # A faster alternative to df.loc inside loops.
share = base["evap_share"]
w = df["Probability Weight"] * np.where(df["Vessel Type"] == "Evaporator", share, 1 - share)
w_numpy = w.to_numpy()
assert np.isclose(w.sum(), 1.0), f"Probability weights do not sum to 1.0, they sum to {w.sum()}."

################################################

def run_engine(seeds, scenarios):
    results = []

    for rep, s in enumerate(seeds):
        
        rep_inputs = make_replications(s, catalog, w_numpy, base, sampled)
        batch = rep_inputs["batch"]
        station_seqs = rep_inputs["station_seqs"]

        for name, fractions in scenarios.items():
            #print(f"Now running inspection scenario '{name}'.")
            vessel_id = 0
            for (v, w_st, sel, s4_t), child in zip(batch, station_seqs):
                 
                rngs = [np.random.default_rng(q) for q in child]   
                state = new_state()
                durations = vessel_durations(v, w_st, s4_t, large_nozzle_dict, suction_to_discharge_dict, base)
                
                station_1(v, w_st[0], base, sampled, inspect_here(sel[0], fractions[1]), rngs[0], durations["s1"], state)
                station_2(v, w_st[1], base, sampled, inspect_here(sel[1], fractions[2]), rngs[1], durations["s2"], state)
                station_3_and_4(v, w_st[2], durations["s3"], durations["s4"], base, sampled, inspect_here(sel[2], fractions[34]), rngs[2], state)
                phi_escaped = phi(debris=state["debris"], shell_id=v["Shell Diameter"], shell_length=v["Shell Length"])
                results.append(dict(rep=rep,
                                    scenario=name,
                                    vessel=vessel_id,
                                    escaped=state["debris"],
                                    phi_escaped=phi_escaped,
                                    service_hours=state["service_hours"],
                                    inspect_hours=state["inspect_hours"],
                                    rework_hours=state["rework_hours"],
                                    cycles=state["cycles"],
                                    flush_hours=state["flush_hours"],
                                    deferred=state["deferred"]))
                vessel_id += 1
    return results

frac_scenarios = {name: scale_fractions(SCENARIOS[name], 1.0) for name in SCENARIOS}
results = run_engine(seeds, frac_scenarios)
results_df = pd.DataFrame(results)
results_df["reworked"] = results_df["cycles"] > 0

rep_means = results_df.groupby(["scenario", "rep"])[["escaped", "phi_escaped", "inspect_hours", "rework_hours", "flush_hours", "cycles", "reworked", "deferred"]].mean()

rep_means["avg_rework_cycles"] = (
    results_df.loc[results_df["reworked"]].groupby(["scenario", "rep"])["cycles"].mean()
)
g = rep_means.groupby("scenario")

# .sem() is Standard Error of the Mean. .mul() multiplies the result by a scalar, series, or DataFrame
half = g.sem().mul(stats.t.ppf((1 - ALPHA / 2), g.size() - 1), axis=0)
engine_summary = pd.concat([g.mean().add_suffix("_mean"), half.add_suffix("_ci_half")], axis=1)

engine_summary = engine_summary.sort_index(
    key=lambda x: pd.Categorical(x, categories=SCENARIO_ORDERING, ordered=True))

engine_summary.to_csv("results.csv", index=True)

# Compare the escaped debris to the baseline scenario of 'none', or no inspection.
wide = rep_means["escaped"].unstack("scenario") # pivot the data columns so "escaped" is now the row and "scenario" is now the columns.
wide = wide[SCENARIO_ORDERING] # reorder the columns to match the scenario ordering.
diff = wide.sub(wide["None"], axis=0) # subtract the escaped debris from the "no inspection" scenario.
diff.to_csv("results.csv", index=True, header=True, mode='a')

# %% Create figures of the means of each scenario with error bars for the confidence intervals.
fig, ax = plt.subplots(1, figsize=(12, 6), sharey=True)
ax.errorbar(
    x=engine_summary.index,
    y=engine_summary["escaped_mean"],
    yerr=engine_summary["escaped_ci_half"],
    fmt='o',
    color='blue',
    ecolor='black',
    capsize=5,
    linestyle="-"
)

ax.set_xlabel("Inspection Scenario")
ax.set_ylabel("Escaped Debris (in$^3$)")
ax.set_title("Mean Escaped Debris with 95% Confidence Intervals")
ax.grid(True, alpha=0.3)

plt.show()

mean_diff = diff.mean()
mean_diff.head(8)

plt.figure(figsize=(12, 6))
plt.plot(
    mean_diff.index,
    mean_diff.values,
    marker='o',
    color='red',
    linestyle='-',
    linewidth=2,
    markersize=8
    )
for i, mean in enumerate(mean_diff.values):
    plt.annotate(
        f"({mean:.5f})",
        (i, mean),
        textcoords="offset points",
        xytext=(15,10),
        ha='center'
    )

plt.xlabel("Inspection Scenario")
plt.ylabel("Mean Difference in Escaped Debris (in$^3$)")
plt.grid(True, alpha=0.3)
plt.xlim(left=-0.5, right=len(mean_diff.index) - 0.5)
plt.ylim(bottom=min(mean_diff.values) - 0.1, top=max(mean_diff.values) + 0.1)
plt.title("Mean Difference in Escaped Debris Compared to No Inspection Scenario Over 20 Replications")
plt.legend(["Mean Difference"])
plt.show()

# %% GOF for distributed per event parameters.

def frozen_dist(row):
    if row["distribution"] == "triangular":
        c = (row["mode"] - row["min"]) / (row["max"] - row["min"])
        return stats.triang(c, loc=row["min"], scale=row["max"] - row["min"])
    if row["distribution"] == "exponential":
        return stats.expon(loc=0, scale= 1 / row["mode"]) # Dropped the upper bound for the exponential distribution, as it is unbounded. The scale parameter is the inverse of the rate parameter (lambda).
    raise ValueError(f"Unsupported distribution type: {row['distribution']}")

def rival_table(sample, families=None):
    families = families if families is not None else ("triang", "weibull_min", "gamma", "lognorm", "norm", "expon")
    rows = []
    for name in families:
        dist = getattr(stats, name)
        params = dist.fit(sample) # fit to the sample

        if params[-2] == 0: # If the location parameter is fixed at 0, reduce the number of parameters by 1. The fit method returns a tuple of parameters, where the last two are the location and scale parameters.
            k = len(params) - 1
        else:
            k = len(params)

        ks = stats.kstest(sample, dist.cdf, args=params).statistic
        aic = 2 * k - 2 * dist.logpdf(sample, *params).sum() # Akaike Information Criterion (AIC). Equation is 2k - 2ln(L), where k is the number of parameters and L is the likelihood of the model given the data.
        rows.append(dict(family=name, ks_stat=ks, aic=aic))
    out = pd.DataFrame(rows)
    out["delta_aic"] = out["aic"] - out["aic"].min()
    return out.sort_values("aic")

def plot_rivals(out, parameter):
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(10, 6))

    delta_aic = ax1.bar(out["family"], out["delta_aic"], color='steelblue', alpha=0.5, edgecolor='black')
    ax1.set_title("Difference in AIC from Min")
    ax1.set_ylabel("Delta AIC")
    ax1.set_xlabel("Distribution Family")
    ax1.bar_label(delta_aic, fmt='%.4f', padding=1.5)
    ax1.tick_params(axis='x', rotation=45)

    ks_statistics = ax2.bar(out["family"], out["ks_stat"], color='seagreen', alpha=0.5, edgecolor='black')
    ax2.set_title("KS Test Statistics")
    ax2.set_ylabel("KS Statistic")
    ax2.set_xlabel("Distribution Family")
    ax2.bar_label(ks_statistics, fmt='%.4f', padding=1.5)
    ax2.tick_params(axis='x', rotation=45)

    fig.suptitle(f"Goodness-of-Fit Analysis for '{parameter}'", fontsize=16)
    plt.tight_layout()
    plt.show()

def gof_row(row, n, rng):
    if row["distribution"] == "triangular":
        families = ("triang", "weibull_min", "gamma", "lognorm", "norm")
        filter_family = "triang"
    elif row["distribution"] == "exponential":
        families = ("expon", "weibull_min", "gamma", "lognorm", "norm")
        filter_family = "expon"
    else:
        families = None
        filter_family = None
    
    d = frozen_dist(row)
    sample = d.rvs(size=n, random_state=rng)
    ks = stats.kstest(sample, d.cdf)
    k = int(np.ceil(np.log2(n) + 1))
    edges = d.ppf(np.linspace(0, 1, k + 1)); edges[0], edges[-1] = -np.inf, np.inf
    obs, _ = np.histogram(sample, bins=edges)
    chi = stats.chisquare(obs, np.full(k, n/k))
    critical_value = stats.chi2.ppf(1-ALPHA, k-1) # There are no parameters estimated from the data, so the degrees of freedom is k-1.
    out = rival_table(sample, families=families)
    plot_rivals(out, parameter=row.name)
    print(out.head(6),"\n")
    filtered_out = out[out["family"] != filter_family]
    rival_row = filtered_out.loc[[filtered_out["delta_aic"].idxmin()]]

    return pd.Series(dict(ks_stat=ks.statistic,
                          ks_p=ks.pvalue,
                          chi2_stat=chi.statistic,
                          critical_value=critical_value,
                          chi2_test_p_value=chi.pvalue,
                          rival_distribution=rival_row["family"].item(),
                          rival_delta_aic=rival_row["delta_aic"].item())
                          )

rng = np.random.default_rng(42)
params_df = pd.DataFrame.from_dict(sampled, orient="index")
params_df = params_df.drop(columns=["role"])
params_df.index.name = "parameter"
params_df["n"] = [N_GOF for _ in sampled.keys()]
params_df[["ks_stat", "ks_p", "chi2_stat", "critical_value", "chi2_test_p_value", "rival_distribution", "rival_delta_aic"]] = params_df.apply(gof_row, axis=1 , n=N_GOF, rng=rng)
params_df.head(11)
# %% The SimPy Line

def append_log(env, log, scen_name, name, resource, t_req, t_grant, t_service_done, t_work_done):
    log.append(dict(scenario=scen_name,
                    vessel=name,
                    resource=resource,
                    request_time=t_req,
                    grant=t_grant,
                    service_end=t_service_done,
                    work_end=t_work_done,
                    release=env.now))

def run_checkpoint(env, scen_name, name, resources, log, inspector_log, station, gen, state, priority):

    for kind, h in gen:
        if kind == "inspect":
            state["inspections"] += 1
            t_req = env.now
            with resources["inspectors"].request(priority=priority) as req:
                yield req
                t_grant = env.now
                yield env.timeout(h)
                append_log(env, log, scen_name, name, "inspectors", t_req, t_grant, env.now, env.now)
                inspector_log.append(dict(scenario=scen_name, vessel=name, checkpoint=station, request_time=t_req, grant=t_grant, release=env.now))
        elif kind =="flush":
            t_req = env.now
            with resources["flush_rigs"].request() as req:
                yield req
                t_grant = env.now
                yield env.timeout(h)
                append_log(env, log, scen_name, name, "flush_rigs", t_req, t_grant, env.now, env.now)
        else:
            yield env.timeout(h)
        state[f"{kind}_hours"] += h

def outage_procedure(env, schedule, resources, outage_log):
    for t_start, dur in schedule:
        yield env.timeout(max(0.0, t_start - env.now))
        t_req = env.now
        reqs = [resources["s1"].request(priority=-1) for _ in range(resources["s1"].capacity)]          # jump the queue
        yield simpy.AllOf(env, reqs)                                                                    # waits for vessels already in service at the station
        t0 = env.now
        yield env.timeout(dur)
        outage_log.append(dict(requested=t_req, start=t0, end=env.now, duration=dur))
        for r in reqs:
            resources["s1"].release(r)

def vessel(env, base, sampled, name, resources, arrival_time, item, rngs, log, outcomes, inspector_log, scen_name, fractions):

    # Parse the inputs
    v, w_st, sel ,s4_t = item
    durations = vessel_durations(v, w_st, s4_t, large_nozzle_dict, suction_to_discharge_dict, base)
    state = new_state()
    # dict(debris=0.0, inspect_hours=0.0, rework_hours=0.0, cycles=0, service_hours=0.0, flush_hours=0.0, deferred=False)
    # checkpoint(state, rng, v, alpha, beta, p_max, insp_p, work_p, clean, rig_free=None)

    r1 = resources["s1"].request(); yield r1        # join the queue for a position; wait until station 1 is free
    s1_start= env.now
    s1_time = durations["s1"]
    add_and_clean(state, v["Station 1 Slag"] * w_st[0], base["s1_cleaning_factor"])
    yield env.timeout(s1_time)                      # work at the station
    s1_service_end = env.now
    
    if inspect_here(sel[0], fractions[1]):
        alpha = base["debris_ratio_alpha_median"]
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s1_inspected"] = True

        gen = checkpoint(state, rngs[0], v, alpha, beta, p_max, sampled["s1_inspection_time"], sampled["s1_rework_time"], base["s1_cleaning_factor"])
        yield from run_checkpoint(env, scen_name, name, resources, log, inspector_log, "s1", gen, state, 0)

    s1_work_end = env.now                            # Process at station 1 ends, waiting for station 2 to become free.

    r2 = resources["s2"].request(); yield r2         # still holding station 1 while requesting station 2; waiting until the station is free
    resources["s1"].release(r1)
    append_log(env, log, scen_name, name, "s1", arrival_time, s1_start, s1_service_end, s1_work_end)
    s2_start = env.now
    s2_time = durations["s2"]
    add_and_clean(state, (v["Station 2 Slag"] + v["Copper Debris"]) * w_st[1], base["s2_cleaning_factor"])
    yield env.timeout(s2_time)                      # work at the station
    s2_service_end = env.now

    if inspect_here(sel[1], fractions[2]):
        alpha = base["debris_ratio_alpha_median"] * v["Station 2 Alpha Multiplier"]
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s2_inspected"] = True

        gen = checkpoint(state, rngs[1], v, alpha, beta, p_max, sampled["s2_inspection_time"], sampled["s2_rework_time"], base["s2_cleaning_factor"])
        yield from run_checkpoint(env, scen_name, name, resources, log, inspector_log, "s2", gen, state, 0)

    s2_work_end = env.now                            # Process at station 2 ends, waiting for station 3 to become free.

    r3 = resources["s3"].request(); yield r3         # still holding station 2 while requesting station 3; waiting until the station is free
    resources["s2"].release(r2)
    append_log(env, log, scen_name, name, "s2", s1_work_end, s2_start, s2_service_end, s2_work_end)
    s3_start = env.now
    s3_time = durations["s3"]
    add_and_clean(state, v["Station 3 Slag"] * w_st[2])
    yield env.timeout(s3_time)                      # work at the station
    s3_end = env.now                                # Process at station 3 ends, releasing to stage 4 with 'unlimited' capacity.
    resources["s3"].release(r3)
    append_log(env, log, scen_name, name, "s3", s2_work_end, s3_start, s3_end, s3_end)

    if inspect_here(sel[2], fractions[34]):
        alpha = base["debris_ratio_alpha_median"] * v["Station 3 Alpha Multiplier"]
        beta = base["debris_detection_beta"]
        p_max = base["debris_detection_rate"]
        state["s34_inspected"] = True

        gen = checkpoint(state, rngs[2], v, alpha, beta, p_max, sampled["s34_inspection_time"], sampled["s4_rework_time"], base["s4_cleaning_factor"],
                                  rig_free=lambda: resources["flush_rigs"].count < resources["flush_rigs"].capacity)
        yield from run_checkpoint(env, scen_name, name, resources, log, inspector_log, "s34", gen, state, 1)

    r4 = resources["s4"].request(); yield r4
    s4_start = env.now
    s4_time = durations["s4"]
    yield env.timeout(s4_time)
    s4_end = env.now
    append_log(env, log, scen_name, name, "s4", s4_start, s4_start, s4_end, s4_end)
    resources["s4"].release(r4)

    phi_escaped = phi(debris=state["debris"], shell_id=v["Shell Diameter"], shell_length=v["Shell Length"])
    outcomes.append(dict(scenario=scen_name, vessel=name, arrival=arrival_time, departure=env.now, phi_escaped=phi_escaped, 
                         shell_diameter=v["Shell Diameter"], shell_length=v["Shell Length"], tube_count=v["Tube Count"], vessel_type=v["Vessel Type"],
                         w1=w_st[0], w2=w_st[1], w3=w_st[2], w4=w_st[3], s4_t=s4_t, sel0=sel[0], sel1=sel[1], sel2=sel[2],
                         **state))

def arrival_generator(env, base, sampled, resources, inter_arrival_times, batch, station_seqs, log, outcomes, inspector_log, scen_name, fractions):
    vessel_id = 0
    for gap, item, child in zip(inter_arrival_times, batch, station_seqs):
        rngs = [np.random.default_rng(q) for q in child]
        yield env.timeout(gap)
        arrival_time = env.now                                                                                          # gap to the next vessel
        env.process(vessel(env, base, sampled, vessel_id, resources, arrival_time, item, rngs, log, outcomes, inspector_log, scen_name, fractions))    # vessel starts its journey
        vessel_id += 1

# Environment (env): holds a virtual clock that jumps from event to event, no real time passes.
# Process: a generator function, one per vessel. 'yield' means "pause here until this event happens".
# Timeout: 'yield env.timeout(t)' means "spend t simulated hours".
# Resource: simpy.Resource(env, capacity=n) is a set of positions with a queue.
# Arrivals: a process that loops forever: wait an exponential gap, then start a vessel process.

def run_simpy_model(seeds, resource_capacities, scenarios, base, sampled, outage_mode="off", sim_length=SIMULATION_LENGTH):

    across_replication_results = dict(logs=[], outcomes=[], outage_log=[], inspector_log=[])
    
    w = df["Probability Weight"] * np.where(df["Vessel Type"] == "Evaporator", base["evap_share"], 1 - base["evap_share"])
    w_numpy = w.to_numpy()

    for rep, s in enumerate(seeds):
        
        rep_inputs = make_replications(s, catalog, w_numpy, base, sampled, outage_mode)
        batch = rep_inputs["batch"]
        interarrival_times = rep_inputs["gaps"]
        station_seqs = rep_inputs["station_seqs"]
        outage_sched = rep_inputs["outage_sched"]

        for scen_name, fractions in scenarios.items():

            env = simpy.Environment()

            resources = {"s1": simpy.PriorityResource(env, capacity=resource_capacities["s1"]),
                        "s2": simpy.Resource(env, capacity=resource_capacities["s2"]),
                        "s3": simpy.Resource(env, capacity=resource_capacities["s3"]),
                        "s4": simpy.Resource(env, capacity=resource_capacities["s4"]),
                        "flush_rigs": simpy.Resource(env, capacity=resource_capacities["flush_rigs"]),
                        "inspectors": simpy.PriorityResource(env, capacity=resource_capacities["inspectors"]),
                        }
            
            log = []
            outcomes = []
            outage_log = []
            inspector_log = []
            env.process(arrival_generator(env, base, sampled, resources, interarrival_times, batch, station_seqs, log, outcomes, inspector_log, scen_name, fractions))
            if outage_sched:
                env.process(outage_procedure(env, outage_sched, resources, outage_log))
            
            env.run(sim_length)
            assert len(outcomes) == N_VESSELS , f"The length of 'outcomes' is expected to be f{N_VESSELS}, was {len(outcomes)}."
            
            for row in log:
                row["rep"] = rep

            for row in outcomes:
                row["rep"] = rep
    
            for row in outage_log:
                row["rep"] = rep
                row["scenario"] = scen_name
    
            for row in inspector_log:
                row["rep"] = rep

            across_replication_results["logs"].append(log)
            across_replication_results["outcomes"].append(outcomes)
            across_replication_results["outage_log"].append(outage_log)
            across_replication_results["inspector_log"].append(inspector_log)

    return across_replication_results
                         
# %% Test Harness
def max_concurrent(intervals):
    """Intervals: (grant, release, weight). Releases sort before acquires at equal times."""
    events = []
    for g, r, w in intervals:               # grant, release, and weight
        events.append((g, 1, w))
        events.append((r, 0 ,-w))
    events.sort()
    level = peak = 0
    for _, _, d in events:
        level += d
        peak = max(peak, level)
    return peak

def run_outage_modes(log_df, outage_df, resources):

    for (rep, scenario, resource), g in log_df.groupby(["rep", "scenario", "resource"]):
        if resource not in resources:
            continue
        intervals = [(r.grant, r.release, 1) for r in g.itertuples()]
        if resource == "s1":
            o = outage_df[(outage_df.rep == rep) & (outage_df.scenario == scenario)]
            intervals += [(r.start, r.end, resources["s1"]) for r in o.itertuples()]
            peak = max_concurrent(intervals)
            assert peak <= resources[resource], f"{resource} over capacity in rep {rep}, {scenario}: {peak} > {resources[resource]}"

def test_unlimited_match() -> bool:
    
    resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)
    unlimited = {k: float('inf') for k in resource_capacities}
    scen = {**{name: scale_fractions(SCENARIOS[name], 1.0) for name in SCENARIOS},
            "late_50": {1: 0, 2: 0, 34: 0.5}}
    sim = run_simpy_model(seeds=seeds, resource_capacities=unlimited, scenarios=scen, base=base, sampled=sampled)
    eng = run_engine(seeds=seeds, scenarios=scen)

    flat_sim = flatten_data(sim["outcomes"])
    sim_outcomes_df = pd.DataFrame(flat_sim) 
    
    eng_outcomes_df = pd.DataFrame(eng)

    merged_df = pd.merge(sim_outcomes_df,
                         eng_outcomes_df,
                         how="inner",
                         on=["scenario", "rep", "vessel"],
                         validate="one_to_one",
                         suffixes=("_sim", "_eng")
                         )
    
    merged_df["sim_time"] = merged_df["departure"] - merged_df["arrival"]
    merged_df["eng_time"] = merged_df["service_hours_eng"] + merged_df["inspect_hours_eng"] + merged_df["rework_hours_eng"] + merged_df["flush_hours_eng"]
    #merged_df.to_csv("merged.csv", index=False)

    try:
        assert np.isclose(merged_df["debris"], merged_df["escaped"], rtol=1e-9, atol=0).all(), "Escaped debris should be equal between the engine and SimPy for unlimited capacity."
        assert np.isclose(merged_df["phi_escaped_sim"], merged_df["phi_escaped_eng"], rtol=1e-9, atol=0).all(), "phi_escaped should be equal between the engine and SimPy for unlimited capacity."
        assert np.isclose(merged_df["inspect_hours_sim"], merged_df["inspect_hours_eng"], rtol=1e-9, atol=0).all(), "Inspection hours should be equal between the engine and SimPy for unlimited capacity."
        assert np.isclose(merged_df["rework_hours_sim"], merged_df["rework_hours_eng"], rtol=1e-9, atol=0).all(), "Rework hours should be equal between the engine and SimPy for unlimited capacity."
        assert np.isclose(merged_df["flush_hours_sim"], merged_df["flush_hours_eng"], rtol=1e-9, atol=0).all(), "Flush hours should be equal between the engine and SimPy for unlimited capacity."
        assert (merged_df["cycles_sim"] == merged_df["cycles_eng"]).all(), "Cycles should be equal between the engine and SimPy for unlimited capacity."
        assert (merged_df["deferred_sim"] == merged_df["deferred_eng"]).all(), "Deferred results should be equal between the engine and SimPy for unlimited capacity."
        assert np.isclose(merged_df["sim_time"], merged_df["eng_time"], rtol=1e-9, atol=0).all(), "The sum of the service, inspection, rework, and flush times from the engine did not equal the departure - arrival time in the sim."
        print("Unlimited match test passed!")
        return True
    
    except AssertionError as e:
        print(str(e))
        return False

def test_reproducibility() -> bool:

    resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)
    unlimited = {k: float('inf') for k in resource_capacities}
    finite = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)

    scen = {name: scale_fractions(SCENARIOS[name], 1.0) for name in SCENARIOS}
    
    capacities = [unlimited, finite]

    for i, capacity in enumerate(capacities):

        ar1 = run_simpy_model(seeds=seeds, resource_capacities=capacity, scenarios=scen, base=base, sampled=sampled)
        ar2 = run_simpy_model(seeds=seeds, resource_capacities=capacity, scenarios=scen, base=base, sampled=sampled)

        flat_ar1_logs = flatten_data(ar1["logs"])
        flat_ar1_outcomes = flatten_data(ar1["outcomes"])
        flat_ar2_logs = flatten_data(ar2["logs"])
        flat_ar2_outcomes = flatten_data(ar2["outcomes"])

        ar1_logs_df = pd.DataFrame(flat_ar1_logs)
        ar1_outcomes_df = pd.DataFrame(flat_ar1_outcomes)
        ar2_logs_df = pd.DataFrame(flat_ar2_logs)
        ar2_outcomes_df = pd.DataFrame(flat_ar2_outcomes)

        try:
            pd.testing.assert_frame_equal(ar1_logs_df, ar2_logs_df)
            pd.testing.assert_frame_equal(ar1_outcomes_df, ar2_outcomes_df)
            print(f"DataFrame reproducibility with {"unlimited" if i == 0 else "finite"} capacity check passed!")
        
        except AssertionError as e:
            print(str(e))
            print(f"Test failed with {"unlimited" if i == 0 else "finite"} capacity.")
            return False
        
    return True

def test_equal_batch() -> bool:
    """Test if batches are equal across scenarios."""
    
    keys = ["rep", "vessel"]
    cols = ["arrival", "shell_diameter", "shell_length", "vessel_type", "tube_count",
            "w1", "w2", "w3", "w4", "sel0", "sel1", "sel2"]
    
    resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)
    unlimited = {k: float('inf') for k in resource_capacities}
    
    scen = {**{f"late_{int(f*100)}": {1: 0, 2: 0, 34: f} for f in (0.25, 0.5, 1.0)},
            "None": scale_fractions(SCENARIOS["None"], 1.0),
            "All_zero": scale_fractions(SCENARIOS["All"], 0.0),
            }

    ar = run_simpy_model(seeds=seeds, resource_capacities=unlimited, scenarios=scen, base=base, sampled=sampled)

    flat_ar_outcomes = flatten_data(ar["outcomes"])
    
    ar_outcomes_df = pd.DataFrame(flat_ar_outcomes)

    ins = ar_outcomes_df.assign(inspected=ar_outcomes_df["inspect_hours"] > 0).pivot(index=["rep", "vessel"],
                                                                                     columns="scenario", values="inspected")

    cols2 = ["debris", "phi_escaped", "inspect_hours", "rework_hours", "flush_hours", "cycles", "deferred"]

    wide = ar_outcomes_df.pivot(index=["rep", "vessel"], columns="scenario", values=cols2)

    try:
        assert (ar_outcomes_df.groupby(keys)[cols].nunique(dropna=False) == 1).all().all(), "Batches must be equal across all scenarios."
        assert (ins["late_25"] <= ins["late_50"]).all() and (ins["late_50"] <= ins["late_100"]).all(), "The number of inspected vessels does not increase with the rate of late inspection."
        assert abs(ins["late_25"].mean() - 0.25) < 0.02, "The selection should be roughly uniform."

        for c in cols2:
            assert(wide[c]["None"] == wide[c]["All_zero"]).all(), f"For column {c}, the values in the 'None' and 'All' scenarios were not equal when inspection rate was set to 0."

        print("Equal batch testing passed!")
        return True
    
    except AssertionError as e:
        print(str(e))
        return False

def test_outages() -> bool:

    resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)
    unlimited = {k: float('inf') for k in resource_capacities}
    finite = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)

    scen = {"None": scale_fractions(SCENARIOS["None"], 1.0)}

    try:
        ar_forced = run_simpy_model(seeds=seeds, resource_capacities=unlimited, scenarios=scen,  base=base, sampled=sampled, outage_mode="forced")
        print("A forced outage was successful when unlimited capacity was used. TypeError should be expected.")
        return False
    except TypeError:
        print("Running a forced outage with unlimited capacity successfully raised a TypeError\nsince the capacities are floats looped through like integers.")

    baseline = run_simpy_model(seeds=seeds, resource_capacities=finite, scenarios=scen, base=base, sampled=sampled)
    ar_off = run_simpy_model(seeds=seeds, resource_capacities=finite, scenarios=scen, base=base, sampled=sampled, outage_mode="off")
    ar_forced = run_simpy_model(seeds=seeds, resource_capacities=finite, scenarios=scen, base=base, sampled=sampled, outage_mode="forced")
    ar_on = run_simpy_model(seeds=seeds, resource_capacities=finite, scenarios=scen, base=base, sampled=sampled, outage_mode="on")

    baseline_log, baseline_outcomes, baseline_outage, baseline_inspector = flatten_dataframe(baseline)
    off_log, off_outcomes, off_outage, off_inspector = flatten_dataframe(ar_off)
    forced_log, forced_outcomes, forced_outage, forced_inspector = flatten_dataframe(ar_forced)
    #on_log, on_outcomes, on_outage, on_inspector = flatten_dataframe(ar_on)

    outage_schedule = []
    for s in seeds:
        dummy_inputs = make_replications(s, catalog, w_numpy, base, sampled, "forced")
        outage_schedule.append((dummy_inputs["outage_sched"][0][0],dummy_inputs["outage_sched"][0][1]))

    schedule_df = pd.DataFrame(outage_schedule, columns=["schedule", "duration"])

    try:
        pd.testing.assert_frame_equal(baseline_log, off_log)
        pd.testing.assert_frame_equal(baseline_outcomes, off_outcomes)
        pd.testing.assert_frame_equal(baseline_outage, off_outage)
        print(f"Baseline vs. 'off' outage mode check passed!")

        assert len(forced_outage) == REPLICATIONS, "For a single scenario, the length of the outage log should equal the number of replications."
        print("Outage log for a single scenario is equal to the the number of replications. Check passed!")

        assert np.isclose(schedule_df["schedule"], forced_outage["requested"], rtol=0, atol=1e-9).all(), "Requested time of the outage should match the scheduled time of the outage."
        assert np.isclose(schedule_df["duration"], forced_outage["duration"], rtol=0, atol=1e-9).all(), "Duration of the outage should match the scheduled duration of the outage."
        print("Scheduled time matches requested time for the outage and scheduled duration matches outage duration. Checks passed!")

        assert (schedule_df["schedule"] <= forced_outage["start"]).all(), "Outage should start on or after when it is scheduled."
        print("Outage starts on or after its scheduled time. Check passed!")

        #run_outage_modes(off_log, off_outage, finite)
        run_outage_modes(forced_log, forced_outage, finite)
        #run_outage_modes(on_log, on_outage, finite)
        print("No station exceeds capacity during outage. Check passed!")
    
    except AssertionError as e:
        print(str(e))
        return False

    return True

def test_priority_inversion() -> bool:
    
    resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)

    scen = {name: scale_fractions(SCENARIOS[name], 1.0) for name in SCENARIOS}

    ar = run_simpy_model(seeds=seeds, resource_capacities=resource_capacities, scenarios=scen, base=base, sampled=sampled)

    flat_logs, flat_outcomes, flat_outage, flat_inspector = flatten_dataframe(ar)

    inspector_df = pd.DataFrame(flat_inspector)

    for _, g in inspector_df.groupby(["rep", "scenario"]):
        
        inpos = g[g.checkpoint != "s34"]
        req, gr = np.sort(inpos.request_time.values), np.sort(inpos.grant.values)
        t = g[g.checkpoint == "s34"].grant.values
        waiting = np.searchsorted(req, t, side="left") - np.searchsorted(gr, t, side="right")  # requests strictly before t
        
        try:
            assert (waiting == 0).all(), "Stations 1 and 2 are higher priority and take precedence over Stations 3 and 4. A late stage inspection took priority over an in-production inspection."
        except AssertionError as e:
            print(str(e))
            return False
        
    print("Priority inversion test passed!")
    return True

def test_simpy():
    
    # If the capacity is unlimited, then the results between the engine and SimPy should be identical.
    if not test_unlimited_match():
        print("Test failed unlimited capacity check between engine and SimPy.")
        return False

    # Running the simulation twice should yield exact results.
    if not test_reproducibility():
        print("Test failed reproducibility check running SimPy model twice with equal seeds.")
        return False
    
    # Batches should be equal across all scenarios and the number of inspected vessels should increase with the late inspection rate.
    if not test_equal_batch():
        print("Test failed equal batch testing and/or inspection rate check.")
        return False

    # Outage mode testing for "off", "forced", and "on".
    if not test_outages():
        print("Test failed during outage mode testing.")
        return False

    # Inspector priority testing.
    if not test_priority_inversion():
        print("Test failed during inspector priority testing.")
        return False
    
    print("All tests passed!")

    return True

assert test_simpy(), "Testing failed, read output to determine failed tests."
# %% Running the SimPy Line; Building KPIs

def erlang_b(c, A):
    """
    Queuing theory formula used to calculate the probability that an arriving call or request is blocked
    when all channels or servers are busy and there is no waiting queue.
    """
    b = 1.0
    for k in range(1, c+ 1):
        b = A * b / (k + A * b)
    return b

def expected_util(rate, mean_service_time, visits, capacity):
    """Based on operational and queueing theory. (arrival rate * mean service time) / capacity"""
    return (rate * visits * mean_service_time) / capacity

def utilization(busy_time, elapsed_time, capacity):
    return (busy_time / (elapsed_time * capacity))

def process_data(across_replication_results, resource_capacities, export_csv=False, return_kpis_only=True):

    ################################### LOG RESULTS ###################################

    flat_logs, flat_outcomes, flat_outage, flat_inspector = flatten_dataframe(across_replication_results)

    rep_logs_df = pd.DataFrame(flat_logs)
    rep_logs_df = rep_logs_df[rep_logs_df["vessel"] > WARMUP_PERIOD]

    grouped_results = rep_logs_df.groupby(["scenario", "rep"])

    group_start = grouped_results["grant"].transform(
        lambda s: s[(rep_logs_df["vessel"] == WARMUP_PERIOD + 1)
                    & (rep_logs_df["resource"] == "s1")].iloc[0]
    )

    group_end = grouped_results["release"].transform(
        lambda s: s[
            (rep_logs_df.loc[s.index, "vessel"] == rep_logs_df.loc[s.index, "vessel"].max())
            & (rep_logs_df["resource"] == "s4")].iloc[0]
    )

    resource_duplicates = rep_logs_df.groupby(["scenario", "rep", "resource"])["resource"].transform("count")

    num_of_vessels = grouped_results["vessel"].transform(
        lambda s: s.nunique()
    )

    rep_logs_df["window_length"] = group_end - group_start
    rep_logs_df["visits_per_vessel"] = resource_duplicates / num_of_vessels

    rep_logs_df["queue_wait"] = rep_logs_df["grant"] - rep_logs_df["request_time"]
    rep_logs_df["service_time"] = rep_logs_df["service_end"] - rep_logs_df["grant"]
    rep_logs_df["work_time"] = rep_logs_df["work_end"] - rep_logs_df["grant"]
    rep_logs_df["blocked_time"] = rep_logs_df["release"] - rep_logs_df["service_end"]
    rep_logs_df["holding_time"] = rep_logs_df["release"] - rep_logs_df["grant"]

    rep_logs_df["utilization"] = rep_logs_df.apply(lambda row: utilization(row["holding_time"], row["window_length"], resource_capacities[row["resource"]]), axis=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            rep_logs_df["scenario"] = pd.Categorical(rep_logs_df["scenario"], categories=SCENARIO_ORDERING, ordered=True)
            rep_logs_df["resource"] = pd.Categorical(rep_logs_df["resource"], categories=RESOURCE_ORDERING, ordered=True)
        
        except Warning:
            print("Not all scenarios in the dataframe exist in the specified ordering, pandas will sort 'rep_logs_df' as default.")

    log_means_df = rep_logs_df.groupby(["rep","resource", "scenario"])[["queue_wait",
                                                                            "service_time",
                                                                            "work_time",
                                                                            "blocked_time",
                                                                            "holding_time",
                                                                            "visits_per_vessel"]].mean()

    # Since the utilization is being tracked cumulatively and the elapsed window is clipped by the last vessel release OR the simulation duration,
    # the last value for each resource and replication is the average utilization.
    station_idx = log_means_df.index.names.index("resource") # Dataframe is multi-index, station_idx is the column index for 'resource'.
    log_means_df["est_util"] = log_means_df.apply(lambda row: expected_util(base["vessel_arrival_rate"], row["holding_time"], row["visits_per_vessel"], resource_capacities[row.name[station_idx]]), axis=1)
    log_means_df["utilization"] = rep_logs_df.groupby(["rep", "resource", "scenario"])["utilization"].sum()
    log_means_df["util_percent_diff"] = ((log_means_df["est_util"] - log_means_df["utilization"]) / log_means_df["utilization"]) * 100

    g = log_means_df.groupby(["scenario", "resource"])

    # .sem() is Standard Error of the Mean. .mul() multiplies the result by a scalar, series, or DataFrame
    half = g.sem().mul(stats.t.ppf((1 - ALPHA / 2), g.size() - 1), axis=0)
    log_summary = pd.concat([g.mean().add_suffix("_mean"), half.add_suffix("_ci_half")], axis=1)
    log_summary["stable"] = (log_summary["queue_wait_mean"] < 10) & (log_summary["util_percent_diff_mean"] < 10)

    ################################### OUTCOMES RESULTS ###################################

    rep_outcomes_df = pd.DataFrame(flat_outcomes)
    rep_outcomes_df = rep_outcomes_df[rep_outcomes_df["vessel"] > WARMUP_PERIOD]
    rep_outcomes_df["reworked"] = rep_outcomes_df["cycles"] > 0
    rep_outcomes_df["granted_flush"] = (rep_outcomes_df["flush_hours"] > 0) & (rep_outcomes_df["deferred"] == False)
    rep_outcomes_df["cycle_time"] =  rep_outcomes_df["departure"] - rep_outcomes_df["arrival"]
    
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            rep_outcomes_df["scenario"] = pd.Categorical(rep_outcomes_df["scenario"], categories=SCENARIO_ORDERING, ordered=True)
        except Warning:
            print("Not all scenarios in the dataframe exist in the specified ordering, pandas will sort 'rep_outcomes_df' as default.")

    grouped_results = rep_outcomes_df.groupby(["scenario", "rep"])

    group_start = grouped_results["arrival"].transform(
        lambda s: s[rep_outcomes_df["vessel"] == WARMUP_PERIOD + 1].iloc[0]
    )

    group_end = grouped_results["departure"].transform(
        lambda s: s[
            rep_outcomes_df.loc[s.index, "vessel"] == rep_outcomes_df.loc[s.index, "vessel"].max()].iloc[0]
    )

    group_total_deferrals = grouped_results["deferred"].transform(
        lambda s: s.sum()
    )

    group_total_granted = grouped_results["granted_flush"].transform(
        lambda s: s.sum()
    )

    flush_rate =  (group_total_deferrals + group_total_granted) / (group_end - group_start)

    rep_outcomes_df["A"] = flush_rate * (PARAMS["s4_rework_time"]["min"] + PARAMS["s4_rework_time"]["mode"] + PARAMS["s4_rework_time"]["max"]) / 3
    rep_outcomes_df["erlang_b"] = rep_outcomes_df.apply(lambda row: erlang_b(resource_capacities["flush_rigs"], row["A"]), axis=1)

    outcome_means_df = rep_outcomes_df.groupby(["scenario", "rep"])[["debris", "phi_escaped", "cycle_time", "inspect_hours", "rework_hours", "flush_hours",
                                                                     "cycles", "reworked", "deferred", "granted_flush", "erlang_b"]].mean()

    outcome_means_df["avg_rework_cycles"] = (
        rep_outcomes_df.loc[rep_outcomes_df["reworked"]].groupby(["scenario", "rep"])["cycles"].mean()
    )

    outcome_means_df["avg_flush_cycle_time"] = (
        rep_outcomes_df.loc[rep_outcomes_df["granted_flush"]].groupby(["scenario", "rep"])["flush_hours"].mean()
    )

    outcome_means_df["deferral_rate"] = outcome_means_df["deferred"] / (outcome_means_df["deferred"] + outcome_means_df["granted_flush"])

    g = outcome_means_df.groupby("scenario")

    # .sem() is Standard Error of the Mean. .mul() multiplies the result by a scalar, series, or DataFrame
    half = g.sem().mul(stats.t.ppf((1 - ALPHA / 2), g.size() - 1), axis=0)
    outcomes_summary = pd.concat([g.mean().add_suffix("_mean"), half.add_suffix("_ci_half")], axis=1)

    ################################### INSPECTOR LOG RESULTS ###################################

    rep_inspector_df = pd.DataFrame(flat_inspector)

    ################################### PAIRED DIFFERENCES ###################################

    # Compare the escaped debris to the baseline scenario of 'none', or no inspection.
    wide = outcome_means_df["debris"].unstack("scenario") # pivot the data columns so "escaped" is now the row and "scenario" is now the columns.

    diff = wide.sub(wide["None"], axis=0) # subtract the escaped debris from the "no inspection" scenario.

    g = diff.groupby(lambda x: "All")

    # .sem() is Standard Error of the Mean. .mul() multiplies the result by a scalar, series, or DataFrame
    half = g.sem().mul(stats.t.ppf((1 - ALPHA / 2), g.size() - 1), axis=0)
    diff_summary = pd.concat([g.mean().add_suffix("_mean"), half.add_suffix("_ci_half")], axis=1)

    #################################### CREATE A SUMMARY KPI TABLE ##################################

    temp_log_summary = log_summary.reset_index()
    temp_outcomes_summary = outcomes_summary.reset_index()
    log_summary_kpi = temp_log_summary[["scenario", "resource", "queue_wait_mean", "utilization_mean", "queue_wait_ci_half", "utilization_ci_half", "stable"]]
    outcomes_summary_kpi = temp_outcomes_summary[["scenario", "inspect_hours_mean", "rework_hours_mean", "flush_hours_mean", "deferral_rate_mean",
                                            "inspect_hours_ci_half", "rework_hours_ci_half", "flush_hours_ci_half", "deferral_rate_ci_half"]]
    outcomes_summary_kpi["added_hours_mean"] = outcomes_summary_kpi["inspect_hours_mean"] + outcomes_summary_kpi["rework_hours_mean"] + outcomes_summary_kpi["flush_hours_mean"]
    outcomes_summary_kpi["added_hours_ci_half"] = outcomes_summary_kpi.apply(lambda row: math.sqrt(row["inspect_hours_ci_half"]**2 + row["rework_hours_ci_half"]**2 + row["flush_hours_ci_half"]**2), axis=1)

    stable_resources = {"s1", "s2", "s3", "flush_rigs", "inspectors"} # Excludes station 4, which does not impact stability.

    log_summary_kpi["stable"] = (
        log_summary_kpi["stable"]
        .where(log_summary_kpi["resource"].isin(stable_resources))
        .groupby(log_summary_kpi["scenario"])
        .transform("all")
    )

    melted = diff_summary.filter(regex="_(mean|ci_half)$").melt(
    var_name="raw_col", 
    value_name="value"
    )

    melted[["scenario", "reduction"]] = melted["raw_col"].str.extract(r"^(.*)_(mean|ci_half)$")
    melted["reduction"] = "reduction_" + melted["reduction"]

    paired_diff_kpi = (
    melted.pivot(index='scenario', columns='reduction', values='value')
    .reset_index()
    .rename_axis(None, axis=1) # Clean up the column index name
    )

    paired_diff_kpi["reduction_mean"] = paired_diff_kpi["reduction_mean"] * -1
    
    kpi_summary = pd.concat([log_summary_kpi, outcomes_summary_kpi, paired_diff_kpi], ignore_index=True)

    ################################### OPTIONAL EXPORT ALL LOGS AS CSV FILE #####################################

    if export_csv:
        rep_logs_df.to_csv("simpy_logs.csv", index=True)
        log_means_df.to_csv("simpy_rep_means_logs.csv", index=True)
        log_summary.to_csv("simpy_results_logs.csv", index=True)
        rep_outcomes_df.to_csv("simpy_outcomes.csv", index=True)
        outcome_means_df.to_csv("simpy_rep_means_outcomes.csv", index=True)
        outcomes_summary.to_csv("simpy_results_outcomes.csv", index=True)
        rep_inspector_df.to_csv("inspector_results.csv", index=True)
        diff.to_csv("paired_diff.csv", index=True)
        diff_summary.to_csv("paired_diff_results.csv", index=True)
        kpi_summary.to_csv("kpi_summary.csv", index=True)

    if return_kpis_only:
        return kpi_summary
    else:
        return rep_logs_df, log_means_df, log_summary, rep_outcomes_df, outcome_means_df, outcomes_summary, rep_inspector_df, diff, diff_summary

resource_capacities = dict(s1=8, s2=8, s3=8, s4=float('inf'), flush_rigs=4, inspectors=6)

start = time.perf_counter()
across_replication_results = run_simpy_model(seeds=seeds, resource_capacities=resource_capacities, scenarios=frac_scenarios, base=base, sampled=sampled)
rep_logs_df, log_means_df, log_summary, rep_outcomes_df, outcome_means_df, outcomes_summary, rep_inspector_df, diff, diff_summary = process_data(across_replication_results, resource_capacities, True, False)
end = time.perf_counter()
print(f"One sim run of {REPLICATIONS} replications of {N_VESSELS} vessels for {SIMULATION_LENGTH} hours takes {(end- start):.2f} seconds.")


# %% Data Visualization of the Model Results

# Data visualization functions.
def plot_wait_and_total_times(log_results_df):
    
    for scenario, group in log_results_df.groupby("scenario"):

        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 12), sharey=True)

        fig.suptitle(f'Queue Time Distributions for {scenario}', fontsize=16, fontweight='bold')

        axes_flat = axes.flatten()                      # Flattens the 2D grid into 1D array for easy indexing
        resources = rep_logs_df[(rep_logs_df["resource"] != "s4") & (rep_logs_df["resource"] != "flush_rigs")]["resource"].unique()

        for idx, resource in enumerate(resources):

            ax = axes_flat[idx]
            subset = group[group["resource"] == resource]


            ax.hist(subset["queue_wait"], bins="sturges", density=False, alpha=0.5, color="steelblue",
                    edgecolor="white", label=f"{resource} Queue Times")
            ax.set_title(f"{resource} Queue Times")
            ax.set_ylabel("Frequency")
            ax.set_xlabel("Hours")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

def plot_scenario_utilization(log_summary_df):
    
    for scenario, group in log_summary_df.groupby("scenario"):
        plot_data =  group[["utilization_mean", "est_util_mean"]].copy()
        plot_data.index = group.index.get_level_values("resource")
        
        custom_labels_1 = [f"({util:.4f})" for util in group["utilization_mean"]]
        custom_labels_2 = [f"({util:.4f})\n{(pct_diff if pct_diff < 0 or pct_diff > 0 else 0):.2f}% Diff" for util, pct_diff in zip(group["est_util_mean"], group["util_percent_diff_mean"])]

        ax = plot_data.plot(kind="bar", figsize=(12,6), color=["steelblue", "rebeccapurple"], width=0.8)
        ax.bar_label(ax.containers[0], labels=custom_labels_1, padding=3)
        ax.bar_label(ax.containers[1], labels=custom_labels_2, padding=3)
        ax.set_title(f"Across-Replication Utilization - Inspection Scenario: {scenario}")
        ax.set_xlabel("Resource")
        ax.set_ylabel("Utilization Mean")
        ax.set_ylim(0,3)
        ax.grid(axis="y", linestyle="-", alpha=0.6)
        plt.tight_layout()
        plt.show()

def plot_erlang_and_deferral_rate(outcomes_summary_df):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,6), sharey=True)
    outcomes_summary_df = outcomes_summary_df[outcomes_summary_df["deferral_rate_mean"].notna()]
    outcomes_summary_df = outcomes_summary_df.reset_index()
    ax1.errorbar(x=outcomes_summary_df["scenario"],
                 y=outcomes_summary_df["deferral_rate_mean"],
                 yerr=outcomes_summary_df["deferral_rate_ci_half"],
                 fmt='o',
                 color='blue',
                 ecolor='black',
                 capsize=5,
                 linestyle="-")
    ax2.errorbar(x=outcomes_summary_df["scenario"],
                 y=outcomes_summary_df["erlang_b_mean"],
                 yerr=outcomes_summary_df["erlang_b_ci_half"],
                 fmt='o',
                 color='crimson',
                 ecolor='black',
                 capsize=5,
                 linestyle="-")
    
    for i, (defer, erlang) in enumerate(zip(outcomes_summary_df["deferral_rate_mean"].values, outcomes_summary_df["erlang_b_mean"].values)):
        ax1.annotate(
            f"({defer:.4f})",
            (i, defer),
            textcoords="offset points",
            xytext=(0,30),
            ha='center'
        )
        ax2.annotate(
            f"({erlang:.4f})",
            (i, erlang),
            textcoords="offset points",
            xytext=(0,30),
            ha='center'
        )
    ax1.set_title("Simulated Deferral Rate")
    ax1.set_ylabel('Rate')
    ax2.set_title("Erlang B")
    ax2.set_ylabel('Rate')
    fig.suptitle('Simulated Deferral Rate vs. Erlang B', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_mean_flush_times(outcomes_summary_df):
    
    fig, ax = plt.subplots(figsize=(12,6), sharey=True)
    outcomes_summary_df = outcomes_summary_df[outcomes_summary_df["avg_flush_cycle_time_mean"].notna()]
    outcomes_summary_df = outcomes_summary_df.reset_index()
    ax.errorbar(x=outcomes_summary_df["scenario"],
                 y=outcomes_summary_df["avg_flush_cycle_time_mean"],
                 yerr=outcomes_summary_df["avg_flush_cycle_time_ci_half"],
                 fmt='o',
                 color='blue',
                 ecolor='black',
                 capsize=5,
                 linestyle="-")
    
    mean_flush_time = (PARAMS["s4_rework_time"]["min"] + PARAMS["s4_rework_time"]["mode"] + PARAMS["s4_rework_time"]["max"]) / 3
    ax.axhline(y=mean_flush_time, color="red", linestyle="--", linewidth=1.5, label=f"Mean Flush Time: {mean_flush_time:.2f} Hours")

    ax.text(
        x=ax.get_xlim()[1] - .02,       # Right edge of the plot
        y=mean_flush_time - 0.03,       # Y-value of the reference line
        s=f"Mean Flush Time: {mean_flush_time:.2f} Hours", 
        color='red',
        va='center',              # Vertically centered ON the line
        ha='right',               # Right-aligned inside the plot
        backgroundcolor='white'   # Masks the line behind the text
)
    
    for i, mean in enumerate(outcomes_summary_df["avg_flush_cycle_time_mean"].values):
        ax.annotate(
            f"({mean:.2f})",
            (i, mean),
            textcoords="offset points",
            xytext=(18,20),
            ha='center'
        )
    ax.set_title("Simulated Flush Hours")
    ax.set_ylabel('Hours')
    fig.suptitle('Simulated Flush Hours Compared to Mean', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
def plot_paired_diff(diff_df):
   
    mean_diff = diff_df.mean()
    n = diff_df.count()
    dof = n -1
    t_crit = stats.t.ppf((1 + (1 - ALPHA)) / 2, df=dof)
    half_width = t_crit * diff_df.sem()
    mean_diff.head(8)

    plt.figure(figsize=(12, 6))
    plt.errorbar(
        x=mean_diff.index,
        y=mean_diff.values,
        yerr=half_width,
        fmt='o',
        color='blue',
        ecolor='black',
        capsize=5,
        linestyle="-")
    
    for i, mean in enumerate(mean_diff.values):
        plt.annotate(
            f"({mean:.5f})",
            (i, mean),
            textcoords="offset points",
            xytext=(15,10),
            ha='center'
        )

    plt.xlabel("Inspection Scenario")
    plt.ylabel("Mean Difference in Escaped Debris (in$^3$)")
    plt.grid(True, alpha=0.3)
    plt.xlim(left=-0.5, right=len(mean_diff.index) - 0.5)
    plt.ylim(bottom=min(mean_diff.values) - 0.1, top=max(mean_diff.values) + 0.1)
    plt.title("Mean Difference in Escaped Debris Compared to No Inspection Scenario Over 20 Replications")
    plt.show()

def plot_phi_escaped(outcome_results_df, vessel_window=[100, 150]):

    for scenario, group in outcome_results_df.groupby("scenario"):

        fig, ax = plt.subplots(figsize=(12,6))
        pivoted = group.pivot(index="vessel", columns="rep", values="phi_escaped")
        pivoted.sort_index()
        threshold_vessels = (outcome_results_df.query(f"scenario == '{scenario}'")["phi_escaped"] > PHI_THRESHOLD).sum()
        total_vessels = (outcome_results_df.query(f"scenario == '{scenario}'")["phi_escaped"] <= PHI_THRESHOLD).sum() + threshold_vessels
        text_str = f"Total of {threshold_vessels} ({((threshold_vessels / total_vessels) * 100):.2f}%) vessels above the threshold."

        ax.plot(
            pivoted.index,
            pivoted.values,
            color="steelblue",
            alpha=0.25,
            linewidth=1,
            label="_nolegend_"
        )

        mean_series = pivoted.mean(axis=1)
        ax.plot(
            mean_series.index,
            mean_series.values,
            color="crimson",
            linewidth=3,
            label="Rep Mean"
        )

        ax.axhline(y=PHI_THRESHOLD, color="red", linestyle="--", linewidth=1.5, label="Phi Threshold")

        ax.text(
            x=vessel_window[1] - 1,       # Right edge of the plot
            y=PHI_THRESHOLD - (0.05 * PHI_THRESHOLD),       # Y-value of the reference line
            s=f"Phi Threshold: {PHI_THRESHOLD:.2e}", 
            color='red',
            va='center',              # Vertically centered ON the line
            ha='right',               # Right-aligned inside the plot
            backgroundcolor='white'   # Masks the line behind the text
    )
        
        box_style = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8)
        ax.text(
            0.58, 0.95, 
            text_str, 
            transform=ax.transAxes, 
            fontsize=12,
            verticalalignment='top', 
            bbox=box_style
        )
        
        ax.plot([], [], color='steelblue', alpha=0.4, linewidth=1, label='Replications')
        
        ax.set_title(f"Escaped Phi Per Vessel - Inspection Scenario: {scenario}")
        ax.set_xlabel("Vessel")
        ax.set_ylabel("Escaped Phi")
        ax.set_xlim(vessel_window[0],vessel_window[1])
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

plot_scenario_utilization(log_summary)
plot_erlang_and_deferral_rate(outcomes_summary)
plot_mean_flush_times(outcomes_summary)
plot_paired_diff(diff)
plot_phi_escaped(rep_outcomes_df)
plot_wait_and_total_times(rep_logs_df)

# %% Experiments Cell

def run_experiment(configs, base, sampled, seeds):
    rows = []
    for cfg in configs:
        outage_mode = cfg.get("outage_mode", "off")
        caps = {**resource_capacities, **cfg.get("capacities", {})}
        res = run_simpy_model(seeds=seeds, resource_capacities=caps, scenarios=cfg["scenarios"], base={**base, **cfg.get("base", {})},
                              sampled={**sampled, **cfg.get("sampled", {})}, outage_mode=outage_mode)
        rows.append(process_data(res, caps, export_csv=False, return_kpis_only=True).assign(experiment=cfg["name"], **cfg.get("meta", {})))
    return pd.concat(rows)

# Experiment 1 Configuration
# 8 placements at fraction, plus Late at 0.1, 0.25, and 0.5, and Station 2 at 0.05 and 0.1.
# For Station 2 at 0.25 and 0.5, add a Station 2 capacity of 10.

late = {f"Late {round(f*100)}%": scale_fractions({1: 0, 2: 0, 34: 1}, f) for f in (0.1, 0.25, 0.5)}
s2 = {f"Station 2 {round(f*100)}%": scale_fractions({1: 0, 2: 1, 34: 0}, f) for f in (0.05, 0.1)}
combo = {"S2 10% + Late 25%": {1: 0, 2: 0.1, 34: 0.25}}
e1a = dict(name="E1a", scenarios={**frac_scenarios, **late, **s2, **combo})
e1b = dict(name="E1b", capacities={"s2": 10}, meta=dict(placement="S2 (cap 10)"),
           scenarios={"None": frac_scenarios["None"],
                      **{f"Station 2 {round(f*100)}%": scale_fractions({1: 0, 2: 1.0, 34: 0}, f) for f in (0.25, 0.5)}})

# Experiment 2 Configuration
# Inspector pairs {2, 4, 6, 8} × rigs {2, 4, 6, 8} for Late at 0.25 and 0.5.

e2 = [dict(name="E2", capacities={"inspectors": p, "flush_rigs": r}, meta=dict(pairs=p, rigs=r),
           scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25},
                      "Late 50%": {1: 0, 2: 0, 34: 0.5}})
                      for p, r in product((2, 4, 6, 8), (2, 4, 6, 8))]

# Experiment 3 Configuration
# The arrival rate at its min, mode, and max, plus the evaporator share at its min and max, on None and Late at 0.25.

p = PARAMS["vessel_arrival_rate"]
arrival_lo_mo_hi = [p["min"], p["mode"], p["max"]]
p = PARAMS["evap_share"]
share_lo_mo_hi = [p["min"], p["mode"], p["max"]]
e3 = [dict(name="E3", meta=dict(arrival_rate=a, evap_share=s),
           scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25}},
           base={"vessel_arrival_rate": a, "evap_share": s})
                      for a, s in product(arrival_lo_mo_hi, share_lo_mo_hi)]

# Experiment 4 Configuration
# The forced outage on and off, on the same scenarios.

e4 = [dict(name="E4", meta=dict(outage_mode=om),
           scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25}}, outage_mode=om,
           base={"s1_breakdown_rate": 0.0025}) for om in ("off", "rate")]            

# Experiment 5 Configuration
# Sweep of all parameters, one at a time. Swept parameters are done at their min, mode, and max.
# Sampled parameters are done at +/- 10%, 25%, and 50% of the mode, bounded by the min/max of the distribution.

e5 = [dict(name="E5", meta=dict(param="anchor", prop="anchor", role="anchor"),
           scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25}},
           capacities={"s2": 8, "inspectors": 6, "flush_rigs": 4})]

pos_perc = [0.1, 0.25, 0.5]
neg_perc = [-x for x in pos_perc]
sampled_test_perc = pos_perc + neg_perc

for param, properties in PARAMS.items():

    # Covered in experiment 3.
    if param == "vessel_arrival_rate" or param == "evap_share":
        continue

    if properties["role"] == "swept":

        for prop, val in islice(properties.items(), 2):             # Skipping the mode as this is covered in the anchor.
                
                e5.append(dict(name="E5", meta=dict(param=param, prop=prop, role=properties["role"]),
                            scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25}},
                            capacities={"s2": 8, "inspectors": 6, "flush_rigs": 4}, base={param: val})) 
                    
    elif properties["role"] == "sampled":
        
        for perc in sampled_test_perc:

            spec = {**properties, **{k: properties[k] * (1 + perc) for k in ("min", "mode", "max")}}

            e5.append(dict(name="E5", meta=dict(param=param, prop=f"{perc*100}%", role=properties["role"]),
                           scenarios={"None": frac_scenarios["None"], "Late 25%": {1: 0, 2: 0, 34: 0.25}},
                           capacities={"s2": 8, "inspectors": 6, "flush_rigs": 4}, sampled={param: spec})) 
    else:
        continue

experiment_1 = pd.DataFrame(run_experiment(configs=[e1a, e1b], base=base, sampled=sampled, seeds=seeds))
experiment_1.to_csv("exp_1.csv", index=True)
experiment_2 = pd.DataFrame(run_experiment(configs=e2, base=base, sampled=sampled, seeds=seeds))
experiment_2.to_csv("exp_2.csv", index=True)
experiment_3 = pd.DataFrame(run_experiment(configs=e3, base=base, sampled=sampled, seeds=seeds))
experiment_3.to_csv("exp_3.csv", index=True)
experiment_4 = pd.DataFrame(run_experiment(configs=e4, base=base, sampled=sampled, seeds=seeds))
experiment_4.to_csv("exp_4.csv", index=True)
experiment_5 = pd.DataFrame(run_experiment(configs=e5, base=base, sampled=sampled, seeds=seeds))
experiment_5.to_csv("exp_5.csv", index=True)

# %% Experiment Data Visualization

SHORT = {"inspectors": "inspector", "flush_rigs": "flush", "s1": "s1", "s2": "s2", "s3": "s3", "s4": "s4"}

# loading / tidying
def load_summary(path):
    """Read an exported summary CSV without pandas turning the scenario named 'None' into NaN."""
    raw = pd.read_csv(path, keep_default_na=False, na_values=[""])
    raw = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    # 'stable' is True/False/blank -> real booleans (astype(bool) on strings or NaN would be wrong)
    raw["stable"] = raw["stable"].map({True: True, False: False, "True": True, "False": False})
    return raw

def tidy_summary(raw, keys):
    """
    The export stacks three tables in one file:
      resource rows (resource != NaN)   -> queue wait / utilization / stable per resource
      effort rows   (added_hours_mean)  -> inspection / rework / flush hours, deferral rate
      reduction rows(reduction_mean)    -> paired reduction in escaped debris vs. 'None'
    Return ONE row per `keys` (e.g. ['scenario','variant'] or ['scenario','pairs','rigs']).
    """
    res = raw[raw["resource"].notna()]
    eff = raw[raw["added_hours_mean"].notna()]
    red = raw[raw["reduction_mean"].notna()]

    w = res.pivot_table(index=keys, columns="resource",
                        values=["queue_wait_mean", "queue_wait_ci_half",
                                "utilization_mean", "utilization_ci_half"])
    w.columns = [f"{SHORT[r]}_{m.replace('queue_wait', 'wait').replace('utilization', 'util')}"
                 for m, r in w.columns]
    w = w.reset_index()

    stab = res.groupby(keys)["stable"].all().rename("stable").reset_index()
    maxu = res.groupby(keys)["utilization_mean"].max().rename("max_util").reset_index()

    eff_cols = ["inspect_hours_mean", "rework_hours_mean", "flush_hours_mean", "deferral_rate_mean",
                "added_hours_mean", "added_hours_ci_half"]
    eff = eff[keys + eff_cols].rename(columns={"deferral_rate_mean": "deferred_mean"})
    red = red[keys + ["reduction_mean", "reduction_ci_half"]]

    out = w.merge(stab, on=keys, how="outer").merge(maxu, on=keys, how="outer")
    out = out.merge(eff, on=keys, how="outer").merge(red, on=keys, how="outer")
    out["deferred_mean"] = out["deferred_mean"].fillna(0.0)
    out["stable"] = out["stable"].fillna(False).astype(bool)
    return out

_PCT = re.compile(r"^(?P<name>.*?)(?: (?P<pct>\d+)%)?$")

def parse_scenario(s):
    """'Late 25%' -> ('Late', .25); 'Station 3 & 4' -> ('Late', 1.0); mixed plans -> (label, NaN)."""
    if s == "None":
        return "None", 0.0
    if "+" in s:                       # e.g. 'S2 10% + Late 25%'
        return s, np.nan
    m = _PCT.match(s)
    name, pct = m["name"], m["pct"]
    frac = int(pct) / 100 if pct else 1.0
    if name == "Station 3 & 4":        # late checkpoint at 100 %
        name = "Late"
    return name, frac

def tidy_e1(path):
    raw = load_summary(path)
    raw["variant"] = raw["placement"].fillna("cap 8")      # E1b rows carry 'S2 (cap 10)'
    e1 = tidy_summary(raw, ["scenario", "variant"])
    parsed = e1["scenario"].map(parse_scenario)
    e1["placement"] = [p for p, _ in parsed]
    e1["fraction"] = [f for _, f in parsed]
    # one line per placement *and* capacity variant (capacity changes the baseline, so don't mix)
    e1["line"] = np.where(e1["variant"] == "cap 8", e1["placement"], e1["placement"] + " (" + e1["variant"].str.replace("S2 \\(|\\)", "", regex=True) + ")")
    return e1

def tidy_e2(path):
    return tidy_summary(load_summary(path), ["scenario", "pairs", "rigs"])

def warn_missing(d, col, what):
    miss = d.loc[d[col].isna(), "scenario"].unique().tolist()
    if miss:
        print(f"[{what}] no '{col}' for: {miss}  (not plotted)")

def _finish(fig, save):
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig

def plot_reduction_vs_fraction(e1, lines=None, y="reduction_mean", yerr="reduction_ci_half", save=None):
    d = e1[(e1["fraction"] > 0) & e1["fraction"].notna()].copy()
    warn_missing(d, y, "E1 reduction")
    d = d[d[y].notna()]
    if lines is None:
        n = d.groupby("line")["fraction"].nunique()
        lines = n[n >= 2].index.tolist()
    fig, ax = plt.subplots(figsize=(8, 5))
    handles = []
    for color, ln in zip(plt.cm.tab10.colors, lines):
        g = d[d["line"] == ln].sort_values("fraction")
        ax.errorbar(g["fraction"], g[y], yerr=g[yerr].fillna(0), color=color, capsize=3, lw=1.5, fmt="-")
        ok = g["stable"]
        ax.scatter(g.loc[ok, "fraction"], g.loc[ok, y], color=color, s=55, zorder=3)
        ax.scatter(g.loc[~ok, "fraction"], g.loc[~ok, y], facecolors="white", edgecolors=color,
                   s=65, linewidths=1.8, zorder=3)
        handles.append(Line2D([], [], color=color, marker="o", label=ln))
    handles.append(Line2D([], [], color="gray", marker="o", markerfacecolor="white", ls="",
                          label="failed stability check"))
    ax.set_xlabel("Fraction of vessels inspected")
    ax.set_ylabel("Reduction in mean escaped debris (in$^3$)")
    ax.set_title("Escaped-debris reduction vs. inspection fraction (95% CI)")
    ax.set_xlim(0, 1.05); ax.grid(alpha=0.3); ax.legend(handles=handles, loc="upper left")
    return _finish(fig, save)

def plot_cost_effectiveness(e1, x="added_hours_mean", y="reduction_mean", yerr="reduction_ci_half",
                            zoom_x=3.0, save=None):
    d = e1[e1["scenario"] != "None"].copy()
    warn_missing(d, y, "E1 cost-effectiveness")
    d = d[d[y].notna()]
    colors = dict(zip(sorted(d["placement"].unique()), plt.cm.tab10.colors))
    st = d[d["stable"] & (d[x] > 0)]
    slope = (st[y] / st[x]).max() if not st.empty else None
    offsets = [(6, 6), (6, -11), (-6, 8)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for k, (ax, dd) in enumerate(((axes[0], d), (axes[1], d[d[x] <= zoom_x]))):
        for pl, g in dd.groupby("placement"):
            ax.errorbar(g[x], g[y], yerr=g[yerr].fillna(0), fmt="none", ecolor=colors[pl], capsize=3, alpha=0.7)
            ok = g["stable"]
            ax.scatter(g.loc[ok, x], g.loc[ok, y], color=colors[pl], s=55, zorder=3,
                       label=pl if k == 0 else None)
            ax.scatter(g.loc[~ok, x], g.loc[~ok, y], facecolors="white", edgecolors=colors[pl],
                       s=65, linewidths=1.8, zorder=3)
        for i, r in enumerate(dd.sort_values(x).itertuples()):
            ax.annotate(r.scenario, (getattr(r, x), getattr(r, y)), textcoords="offset points",
                        xytext=offsets[i % len(offsets)], fontsize=7)
        if slope is not None:
            xs = np.array([0, (zoom_x if k else d[x].max()) * 1.05])
            ax.plot(xs, slope * xs, "k--", lw=1,
                    label=f"best stable efficiency ({slope:.3f} in$^3$/h)" if k == 0 else None)
        ax.set_xlabel("Added hours per vessel (inspection + rework + flush)")
        ax.set_ylabel("Reduction in mean escaped debris (in$^3$)")
        ax.set_title("All plans" if k == 0 else f"Zoom: up to {zoom_x:g} h per vessel", fontsize=11)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Cost-effectiveness of inspection plans (hollow = failed stability check)", fontsize=12)
    return _finish(fig, save)

def plot_resource_heatmaps(e2, scenario, metrics=None, anchor=(6, 4), save=None):
    metrics = metrics or [("deferred_mean", "Deferral share", "viridis_r", "{:.2f}"),
                          ("reduction_mean", "Escaped-debris reduction (in$^3$)", "viridis", "{:.3f}"),
                          ("inspector_wait_mean", "Inspector queue wait (h)", "magma_r", "{:.2f}")]
    d = e2[e2["scenario"] == scenario]
    pairs, rigs = sorted(d["pairs"].unique()), sorted(d["rigs"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.6))
    for ax, (col, title, cmap, fmt) in zip(np.atleast_1d(axes), metrics):
        grid = d.pivot(index="rigs", columns="pairs", values=col).loc[rigs, pairs]
        stable = d.pivot(index="rigs", columns="pairs", values="stable").loc[rigs, pairs].astype(bool)
        im = ax.imshow(grid.values, origin="lower", cmap=cmap, aspect="auto")
        for i, r in enumerate(rigs):
            for j, p in enumerate(pairs):
                ax.text(j, i, fmt.format(grid.loc[r, p]), ha="center", va="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.65, lw=0))
                if not stable.loc[r, p]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="//",
                                           edgecolor="gray", lw=0))
        if anchor and anchor[0] in pairs and anchor[1] in rigs:
            ax.add_patch(Rectangle((pairs.index(anchor[0]) - 0.5, rigs.index(anchor[1]) - 0.5), 1, 1,
                                   fill=False, edgecolor="red", lw=2))
        ax.set_xticks(range(len(pairs)), [str(p) for p in pairs])
        ax.set_yticks(range(len(rigs)), [str(r) for r in rigs])
        ax.set_xlabel("Inspector pairs"); ax.set_ylabel("Flush rigs"); ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{scenario} (hatched = failed stability check, red box = anchor)", fontsize=12)
    return _finish(fig, save)

def smallest_stable(e2, scenario, max_deferral=0.05, stable_col="stable"):
    """Smallest (pairs + rigs) configuration that is stable and defers at most max_deferral."""
    d = e2[(e2["scenario"] == scenario) & e2[stable_col] & (e2["deferred_mean"] <= max_deferral)]
    if d.empty:
        return None
    best = d.assign(total=d["pairs"] + d["rigs"]).sort_values(["total", "pairs"]).iloc[0]
    return best[["pairs", "rigs", "deferred_mean", "reduction_mean"]]

def tidy_e3(path):
    return tidy_summary(load_summary(path), ["scenario", "arrival_rate", "evap_share"])

def tidy_e4(path):
    return tidy_summary(load_summary(path), ["scenario", "outage_mode"])

def tidy_e5(path):
    return tidy_summary(load_summary(path), ["scenario", "param", "prop", "role"])

def plot_demand_sweep(e3, scenario="Late 25%", x="arrival_rate", group="evap_share", save=None):
    """E3: utilization, deferral, reduction and Station-1 wait vs arrival rate; one line per evaporator share."""
    d = e3[e3["scenario"] == scenario]
    anchor_x = np.sort(d[x].unique())[len(d[x].unique()) // 2]       # middle value = mode
    panels = [("max_util", "Max resource utilization", False),
              ("deferred_mean", "Deferral share", False),
              ("reduction_mean", "Escaped-debris reduction (in$^3$)", False),
              ("s1_wait_mean", "Station 1 queue wait (h)", True)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
    for ax, (col, title, logy) in zip(axes, panels):
        for color, (gv, g) in zip(plt.cm.tab10.colors, d.groupby(group)):
            g = g.sort_values(x)
            if col == "reduction_mean":
                ax.errorbar(g[x], g[col], yerr=g["reduction_ci_half"], color=color, capsize=3, lw=1.3)
            else:
                ax.plot(g[x], g[col], "-", color=color, lw=1.3)
            ok = g["stable"]
            ax.scatter(g.loc[ok, x], g.loc[ok, col], color=color, s=45, zorder=3, label=f"{group} = {gv:g}")
            ax.scatter(g.loc[~ok, x], g.loc[~ok, col], facecolors="white", edgecolors=color, s=55,
                       linewidths=1.6, zorder=3)
        ax.axvline(anchor_x, color="gray", ls=":", lw=1)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(np.sort(d[x].unique()), [f"{v:.2f}" for v in np.sort(d[x].unique())])
        ax.set_xlabel("Arrival rate (vessels/h)"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Demand sweep, {scenario} (hollow = failed stability check; dotted = anchor rate)", fontsize=12)
    return _finish(fig, save)

def plot_outage_modes(e4, scenario="Late 25%", stations=("s1", "s2", "s3", "inspector"), save=None):
    """E4: queue wait by station (symlog) and escaped-debris reduction for each Station 1 outage mode."""
    d = e4[e4["scenario"] == scenario].reset_index(drop=True)
    modes = d["outage_mode"].tolist()
    w = 0.8 / len(modes)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    for k, m in d.iterrows():
        xs = np.arange(len(stations)) + k * w
        a1.bar(xs, [m[f"{s}_wait_mean"] for s in stations], w, yerr=[m[f"{s}_wait_ci_half"] for s in stations],
               capsize=3, color=plt.cm.tab10.colors[k], hatch="" if m["stable"] else "//",
               edgecolor="k" if not m["stable"] else "none", label=f"{m['outage_mode']}" + ("" if m["stable"] else " (failed stability)"))
    a1.set_xticks(np.arange(len(stations)) + w * (len(modes) - 1) / 2, [s.upper() if s[0] == "s" else s for s in stations])
    a1.set_yscale("symlog", linthresh=0.1)
    a1.set_ylabel("Mean queue wait (h)"); a1.set_title("Queue wait by station", fontsize=10)
    a1.grid(alpha=0.3, axis="y"); a1.legend(title="Station 1 outage")
    a2.bar(modes, d["reduction_mean"], yerr=d["reduction_ci_half"], capsize=4, color=plt.cm.tab10.colors[:len(modes)])
    a2.set_ylim(0, None); a2.set_ylabel("Reduction in escaped debris (in$^3$)")
    a2.set_title("Debris reduction", fontsize=10); a2.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Station 1 outage modes, {scenario}", fontsize=12)
    return _finish(fig, save)

def plot_tornado(e5, scenario="Late 25%", metric="reduction_mean", min_effect=1e-9, save=None):
    """
    E5 one-at-a-time sensitivity. Bar = change in `metric` vs the anchor run.
    swept params: 'min' / 'max' of the elicited range; sampled params: -/+ 10, 25, 50 % (nested, light = 50 %).
    Blue = low end, orange = high end. x marks a level that failed the stability check.
    Inputs with exactly zero effect are listed in the footnote instead of drawn.
    """
    d = e5[e5["scenario"] == scenario].copy()
    base = d.loc[d["param"] == "anchor", metric].iloc[0]
    base_ci = d.loc[d["param"] == "anchor", "reduction_ci_half"].iloc[0]
    d = d[d["param"] != "anchor"]
    d["delta"] = d[metric] - base
    def side(p):
        return "low" if p in ("min",) or p.startswith("-") else "high"
    def width(p):
        return 0.5 if p.startswith(("-50", "50")) else 0.25 if p.startswith(("-25", "25")) else 0.1
    d["side"] = d["prop"].map(side)
    d["w"] = d["prop"].map(lambda p: 1.0 if p in ("min", "max") else width(p.lstrip("-")))
    eff = d.groupby("param")["delta"].apply(lambda s: s.abs().max())
    none = eff[eff < min_effect].index.tolist()
    order = eff[eff >= min_effect].sort_values().index
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.8))
    col = {"low": "tab:blue", "high": "tab:orange"}
    for y, p in enumerate(order):
        g = d[d["param"] == p]
        for _, r in g.sort_values("w", ascending=False).iterrows():
            ax.barh(y, r["delta"], color=col[r["side"]], alpha=0.35 + 0.6 * (1 - r["w"]) if r["w"] < 1 else 0.85, height=0.62)
            if not r["stable"]:
                ax.plot(r["delta"], y, "kx", ms=8, mew=2)
    ax.axvspan(-base_ci, base_ci, color="gray", alpha=0.12, label="anchor 95% CI half-width")
    ax.axvline(0, color="k", lw=1)
    labels = [f"{p}{' (range)' if (d[d['param']==p]['role']=='swept').any() else ''}" for p in order]
    ax.set_yticks(range(len(order)), labels, fontsize=8)
    ax.set_xlabel(f"Change in {metric} vs anchor ({base:.3f})")
    ax.set_title("One-at-a-time sensitivity: blue = low end, orange = high end, x = failed stability", fontsize=10)
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3, axis="x")
    if none:
        fig.text(0.01, -0.01, "No effect on this metric: " + ", ".join(none), fontsize=7, va="top", wrap=True)
    return _finish(fig, save)

# V&V table
def vv_row(check, kind, expected, observed, tol=None, rel_tol=None, ci_half=None, note=""):
    """Pass if |obs-exp| <= tol, or <= rel_tol*|exp|, or expected lies inside observed +/- ci_half; else exact match."""
    diff = observed - expected
    if rel_tol is not None:
        ok, crit = abs(diff) <= rel_tol * abs(expected), f"within {rel_tol:.0%}"
    elif tol is not None:
        ok, crit = abs(diff) <= tol, f"|diff| <= {tol:g}"
    elif ci_half is not None:
        ok, crit = abs(diff) <= ci_half, "within 95% CI"
    else:
        ok, crit = observed == expected, "exact match"
    return dict(Check=check, Type=kind, Expected=expected, Observed=observed, Criterion=crit,
                Result="PASS" if ok else "FAIL", Note=note)

def vv_manual(check, kind, criterion, result, note=""):
    """For checks that live in your test suite or outside the CSVs (result = 'PASS' / 'FAIL' / 'FLAG')."""
    return dict(Check=check, Type=kind, Expected="-", Observed="-", Criterion=criterion, Result=result, Note=note)

def vv_from_results(e1, e2, e3, e4, e5, expected_util=None, anchor=("Late 25%", 6, 4)):
    """Checks that can be computed straight from the tidy experiment tables."""
    rows = []
    sc, pr, rg = anchor
    # 1. simulated vs analytic utilization, no-inspection baseline (expected from expected_util(), per station)
    base = e1[(e1["scenario"] == "None") & (e1["variant"] == "cap 8")].iloc[0]
    for st, exp in (expected_util or {"s1": 0.55, "s2": 0.83, "s3": 0.45}).items():
        rows.append(vv_row(f"Utilization vs analytic, {st.upper()} (no inspection)", "Validation", exp,
                           base[f"{st}_util_mean"], rel_tol=0.10, note="same criterion as stability check"))
    # 2. cross-experiment consistency at the anchor (common random numbers)
    pts = {"E1": e1[(e1.scenario == sc) & (e1.variant == "cap 8")].iloc[0],
           "E2": e2[(e2.scenario == sc) & (e2.pairs == pr) & (e2.rigs == rg)].iloc[0],
           "E3": e3[(e3.scenario == sc) & np.isclose(e3.arrival_rate, e3.arrival_rate.unique()[1]) & np.isclose(e3.evap_share, 0.8)].iloc[0],
           "E4": e4[(e4.scenario == sc) & (e4.outage_mode == "off")].iloc[0],
           "E5": e5[(e5.scenario == sc) & (e5.param == "anchor")].iloc[0]}
    for col, label in (("reduction_mean", "reduction"), ("deferred_mean", "deferral share"), ("added_hours_mean", "added hours")):
        vals = [p[col] for p in pts.values()]
        rows.append(vv_row(f"Anchor {label} identical across E1-E5", "Verification", vals[0], max(vals, key=lambda v: abs(v - vals[0])),
                           tol=1e-9, note="max deviation from E1"))
    # 3. baseline sanity: no inspection -> zero added hours and zero reduction
    z = e1[e1.scenario == "None"]
    rows.append(vv_row("'None' scenario adds no hours / removes no debris", "Verification", 0.0,
                       float(z[["added_hours_mean", "reduction_mean"]].abs().max().max()), tol=1e-9))
    # 4. added hours = inspection + rework + flush
    e = e1.dropna(subset=["added_hours_mean"])
    res = (e["added_hours_mean"] - e[["inspect_hours_mean", "rework_hours_mean", "flush_hours_mean"]].sum(axis=1)).abs().max()
    rows.append(vv_row("Added hours = inspect + rework + flush", "Verification", 0.0, float(res), tol=1e-6))
    # 5. monotonicity: reduction non-decreasing in inspection fraction (stated order, cap 8)
    for name in ("Late", "Station 2"):
        g = e1[(e1.placement == name) & (e1.variant == "cap 8") & (e1.fraction > 0)].sort_values("fraction")
        ok = bool((g["reduction_mean"].diff().dropna() >= 0).all())
        rows.append(vv_manual(f"Reduction non-decreasing in {name} fraction", "Validation", "monotone over " +
                              ", ".join(f"{f:.0%}" for f in g.fraction), "PASS" if ok else "FAIL"))
    # 6. more flush rigs never increase deferral (at each pair count, Late 25 %)
    d2 = e2[e2.scenario == sc]
    ok = all((g.sort_values("rigs")["deferred_mean"].diff().dropna() <= 1e-3).all() for _, g in d2.groupby("pairs"))
    rows.append(vv_manual("Deferral non-increasing in flush rigs (E2)", "Validation", "each pair count, tol 0.001", "PASS" if ok else "FAIL"))
    return rows

def vv_table(rows, save_csv=None, save_png=None):

    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(save_csv, index=False)
    if save_png:
        show = df.copy()
        for c in ("Expected", "Observed"):
            show[c] = show[c].map(lambda v: f"{v:.4g}" if isinstance(v, (int, float)) else v)
        fig, ax = plt.subplots(figsize=(13, 0.42 * len(df) + 1))
        ax.axis("off")
        t = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="left")
        t.auto_set_font_size(False); t.set_fontsize(8); t.auto_set_column_width(range(len(df.columns)))
        ri = list(df.columns).index("Result")
        for i, r in enumerate(df["Result"], start=1):
            t[i, ri].set_facecolor("#c8e6c9" if r == "PASS" else "#ffe0b2" if r == "FLAG" else "#ffcdd2")
        fig.savefig(save_png, dpi=200, bbox_inches="tight")
    return df

# %% Data Visualization for Experiments

e1 = tidy_e1("exp_1.csv"); e2 = tidy_e2("exp_2.csv"); e3 = tidy_e3("exp_3.csv"); e4 = tidy_e4("exp_4.csv"); e5 = tidy_e5("exp_5.csv")
plot_reduction_vs_fraction(e1, save="e1_reduction.png")
plot_cost_effectiveness(e1, save="e1_cost.png")
plot_resource_heatmaps(e2, "Late 25%", save="e2_late25.png")
plot_demand_sweep(e3, save="e3_late25.png")
plot_outage_modes(e4, save="e4_late25.png")
plot_tornado(e5, save="e5_late25.png")
vv_table(vv_from_results(e1, e2, e3, e4, e5), save_csv="vv.csv", save_png="vv.png")