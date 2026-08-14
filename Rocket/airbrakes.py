import csv
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from MAPLEAF.Motion import AeroParameters, ForceMomentSystem, Vector
from MAPLEAF.Rocket import RocketComponent, FixedMass, AeroFunctions
from MAPLEAF.IO import SubDictReader

__all__ = ["AirBrakes"]

STEP = 0.1  
 
 
def controller(time, deployment_level, rocketState, elevation, target_apogee, stage):
    def _snap(level):
        ''' Round to nearest 0.1, no floating-point drift (e.g. 0.30000000004) '''
        return round(round(level / STEP) * STEP, 1)
    
    # elevation cached at __init__ — EnvironmentalConditions doesn't carry it
    alt_AGL = rocketState.position.Z - elevation
    vz      = rocketState.velocity.Z
 
    if ((stage.engineShutOffTime and time < stage.engineShutOffTime)
            or alt_AGL < 500.0 or vz <= 0.0):
        return _snap(max(0.0, deployment_level - STEP))
 
    predicted_apogee = alt_AGL + vz**2 / (2 * 9.81)
    delta = STEP if predicted_apogee > target_apogee else -STEP
    return _snap(max(0.0, min(1.0, deployment_level + delta)))
 
 
class AirBrakes(FixedMass, RocketComponent):
 
    def __init__(self, componentDictReader, rocket, stage):
        FixedMass.__init__(self, componentDictReader, rocket, stage)
        # self.position, self.inertia, self.name set by FixedMass
 
        envReader      = SubDictReader("Environment.LaunchSite", rocket.simDefinition)
        self.elevation = envReader.getFloat("elevation")
        self.targetApogee = componentDictReader.getFloat("targetApogee")
 
        rows  = list(csv.DictReader(open(componentDictReader.getString("cdTablePath"))))
        deps  = sorted({float(r["deployment_level"]) for r in rows})
        machs = sorted({float(r["mach"])             for r in rows})
        grid  = np.zeros((len(deps), len(machs)))
        di, mi = {v: i for i, v in enumerate(deps)}, {v: i for i, v in enumerate(machs)}
        for r in rows:
            grid[di[float(r["deployment_level"])], mi[float(r["mach"])]] = float(r["cd"])
        self._interp    = RegularGridInterpolator((np.array(deps), np.array(machs)), grid, method="linear", bounds_error=False, fill_value=None)
        self._depRange  = (deps[0],  deps[-1])
        self._machRange = (machs[0], machs[-1])
 
        ref = componentDictReader.getString("referenceArea").strip()
        self._aref = None if ref.lower() == "none" else float(ref)
 
        self._samplingRate   = componentDictReader.getFloat("samplingRate")
        self._lastCtrlTime   = -1e9
        self.deploymentLevel = 0.0
 
    def getAppliedForce(self, rocketState, time, environment, CG):
        if (time - self._lastCtrlTime) >= 1.0 / self._samplingRate:
            self.deploymentLevel = controller(time, self.deploymentLevel, rocketState, self.elevation, self.targetApogee, self.stage)
            self._lastCtrlTime = time

        Mach = AeroParameters.getMachNumber(rocketState, environment)
        Aref = self._aref if self._aref is not None else self.rocket.Aref
        Cd   = float(self._interp([[np.clip(self.deploymentLevel, *self._depRange), np.clip(Mach, *self._machRange)]]))
 
        return AeroFunctions.forceFromCdCN(rocketState, environment, Cd, 0, self.position, Aref)