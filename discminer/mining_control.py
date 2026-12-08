"""
Useful repeating code
"""
import numpy as np
import argparse
import runpy
import sys
import os

path_mining = os.path.dirname(os.path.realpath(__file__)) + '/mining/'

SMALL_SIZE = 10
MEDIUM_SIZE = 15
BIGGER_SIZE = 22

def _parse_epsfcn(value):
    value_lower = value.lower()
    if value_lower == 'auto':
        return 'auto'
    if value_lower in ['none', 'scipy']:
        return None

    try:
        epsfcn = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "epsfcn must be 'auto', 'none', 'scipy', or a positive number"
        )

    if not np.isfinite(epsfcn) or epsfcn <= 0:
        raise argparse.ArgumentTypeError(
            "numeric epsfcn must be finite and positive"
        )
    return epsfcn

def _check_and_return_parser(parserobj, prog='', description=''):
    if parserobj is None:
        parser = argparse.ArgumentParser(prog=prog, description=description)
    elif isinstance(parserobj, argparse._SubParsersAction):
        parser = parserobj.add_parser(prog, help=description)
    elif isinstance(parserobj, argparse.ArgumentParser):
        parser = parserobj
    else:
        print("Please provide a valid parser object from the argparse library...")
        sys.exit()
    return parser

#Customised action (from https://stackoverflow.com/questions/25295487/python-argparse-value-range-help-message-appearance)
class Range(argparse.Action):
    def __init__(self, minimum=None, maximum=None, *args, **kwargs):
        self.min = minimum
        self.max = maximum
        kwargs["metavar"] = "[%d, %d]" % (self.min, self.max)
        super(Range, self).__init__(*args, **kwargs)

    def __call__(self, parser, namespace, value, option_string=None):
        value = np.asarray(value)
        ind = (value >= self.min) & (value <= self.max)
        if not ind.all():
            msg = 'invalid choice: %r (choose value from [%d, %d])' % (value, self.min, self.max)
            raise argparse.ArgumentError(self, msg)
        setattr(namespace, self.dest, value)
        
#**************************************
#DEFINE AND CUSTOMISE MINING ARGUMENTS
#-------------------->
def _mining_channels(parserobj, prog='channels', description='Make model channel maps and compare to data'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-mb', '--make_beam', default=-1, choices=[-1,0,1], type=int,
                        help="Convolve by beam? DEFAULTS to -1 (convolve if downsampling size used for fit < beam size)")
    #Define and parse additional arguments. 'True' means 'enable' the argument, they can default to different values; use -h for help.
    add_parser_args(parser, planck=True, Rinner=0.0, Router=1.0, absolute_Rinner=True, absolute_Router=True, writefits=1) 
    return parser

def _mining_moments1d(parserobj, prog='moments1d', description='Make (gaussian, bell, or quadratic) moment maps and save output into .fits files'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-pk', '--peakkernel', default=1, type=int,
                        help="Return peak from fitted kernel (1) or global peak intensity (0). DEFAULTS to 1 (Return peak from kernel).")
    parser.add_argument('-fc', '--fit_continuum', default=0, type=int,
                        help="Fit continuum and save into .fits file? DEFAULTS to 0.")
    parser.add_argument('-eps', '--epsfcn', default='auto', type=_parse_epsfcn,
                        help="LM finite-difference step: 'auto', 'none'/'scipy', or a positive number. DEFAULTS to 'auto'.")
    parser.add_argument('-fdata', '--fit_data', default=1, type=int,
                        help="Fit datacube and save moments into .fits files? DEFAULTS to 1.")
    parser.add_argument('-fmodel', '--fit_model', default=1, type=int,
                        help="Fit modelcube and save moments into .fits files? DEFAULTS to 1.")    
    add_parser_args(parser, kernel=True, planck=True, sigma=3)
    return parser

def _mining_moments2d(parserobj, prog='moments2d', description='Make (double Gauss or double Bell) moment maps and save output into .fits files'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-ni', '--niter', default=10, type=int,
                        help="Number of iterations to re-do fit on hot pixels. DEFAULS to 10.")
    parser.add_argument('-ne', '--neighs', default=5, type=int,
                        help="Number of neighbour pixels on each side of hot pixel considered for the iterative fit. DEFAULS to 5.")
    parser.add_argument('-ncpus', '--ncpus', default=None, type=int,
                        help="Number of CPUs to run the initial fit. DEFAULTS to None (use all available cores).")    
    parser.add_argument('-fdata', '--fit_data', default=1, type=int,
                        help="Fit datacube and save moments into .fits files? DEFAULTS to 1.")
    parser.add_argument('-fmodel', '--fit_model', default=1, type=int,
                        help="Fit modelcube and save moments into .fits files? DEFAULTS to 1.")
    add_parser_args(parser, kernel='doublebell', kind=True, planck=True, sigma=3)
    return parser

def _mining_skewkurt(parserobj, prog='skewkurt', description='Make skewness and kurtosis maps, and save output into .fits files'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-fdata', '--fit_data', default=1, type=int,
                        help="Fit datacube and save moments into .fits files? DEFAULTS to 1.")
    parser.add_argument('-fmodel', '--fit_model', default=1, type=int,
                        help="Fit modelcube and save moments into .fits files? DEFAULTS to 1.")
    parser.add_argument('-mirror', '--mirror', default=1, type=int,
                        help="Mirror the blue- and red-width metrics across the disc minor axis? DEFAULTS to 1.")
    parser.add_argument('-mt', '--mtype', default='intensity', type=str,
                        help="Use intensity or velocity distribution to calculate maps. DEFAULTS to 'intensity'.")    
    add_parser_args(parser, sigma=3)
    return parser

def _mining_moment_residuals(parserobj, prog='moment+residuals', description='Show Data vs Model moment map and residuals'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, sigma=3, surface=True, smooth=True, cmap_mom=True, vmin=True, vmax=True, cmap_res=True, clim=True,
                    mask_phi=True, mask_R=True, Router=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True)  
    return parser

def _mining_moment_offset(parserobj, prog='moment+offset', description='Show moment map and a zoom-in illustrating offset from the centre'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-scontours', '--show_contours', default=1, type=int, help="Overlay moment map contours? DEFAULTS to 1.")
    parser.add_argument('-zoom', '--zoom_size', default=100, type=float, help="Physical size of the zoom-in region. DEFAULTS to 100 au.")
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, sigma=True, show_continuum='none', surface=True, smooth=True, cmap_mom=True, vmin=True, vmax=True,
                    radius_planet=True, phi_planet=True, label_planet=True, input_coords=True)
    return parser

def _mining_canvas_3d(parserobj, prog='canvas3d', description='Display moment or residual map in a 3D canvas'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-t', '--type', default='residuals', type=str,
                        choices=['data', 'model', 'residuals'],
                        help="Visualise main observables in 3D. DEFAULTS to 'residuals'")
    parser.add_argument('-d', '--density', default=1, type=int,
                        help="Total points shown: ntot/args.density. DEFAULTS to 1")
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, surface=True, smooth=True, cmap_mom=True, cmap_res=True)
    return parser

def _mining_residuals_deproj(parserobj, prog='residuals+deproj', description='Show residuals from a moment map, deprojected onto the disc reference frame'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-fontsize', '--fontsize', default=MEDIUM_SIZE, type=int, help="Smallest font size in figure. DEFAULTS to %d."%MEDIUM_SIZE)
    parser.add_argument('-snsky', '--show_nsky', default=1, type=int, help="Overlay Nsky axis on round map? DEFAULTS to 1.")
    parser.add_argument('-sxaxis', '--show_xaxis', default=1, type=int, help="Show reference xaxis below round map? DEFAULTS to 1.")
    parser.add_argument('-stitle', '--show_title', default=1, type=int, help="Show title at the top of the map? DEFAULTS to 1.")
    parser.add_argument('-rlabels', '--rlabels', default=1, type=int, help="Show radial labels on the map? DEFAULTS to 1.")
    parser.add_argument('-azlabels', '--azlabels', default=1, type=int, help="Show azimuthal labels on the map? DEFAULTS to 1.")
    parser.add_argument('-qcbar', '--quadrant_cbar', default=0, type=int, help="Quadrant for round colorbar. If 0, infer best quadrant. DEFAULTS to 0.")
    
    add_parser_args(
        parser,
        moment=True, kernel=True, channel_id=True, kind=True, sigma=3, surface=True, projection=True, Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True, smooth=True,
        show_continuum=True, show_filaments=True, spiral_ids=True, spiral_type=True, spiral_moment=True, colorbar=True, cmap_res=True, clim=True,
        mask_R=True, mask_phi=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_residuals_filaments(parserobj, prog='filaments', description='Extract filamentary structures from moment map residuals with FilFinder'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-longpath', '--longpath', default=0, type=int, help="Use longpath skeleton of filaments. DEFAULTS to 0.")
    parser.add_argument('-mw', '--make_filwidth', default=1, type=int, help="Extract filaments width? DEFAULTS to 1.")
    parser.add_argument('-wobj', '--writeobj', default=1, type=int, help="Write filament properties into file? DEFAULTS to 1.")
    
    add_parser_args(
        parser,
        moment=True, kernel=True, channel_id=True, kind=True, sigma=3, surface=True, projection=True,
        Rinner=1, Router=True, smooth=True, mask_R=True, mask_phi=True,
        spiral_ids=True, spiral_type=True, spiral_moment=True, 
        radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_filaments_vz(parserobj, prog='filaments+vz', description='Examine filament velocity structure assuming vertical motions and overlay azimuthally averaged vz'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-longpath', '--longpath', default=0, type=int, help="Use longpath skeleton of filaments. DEFAULTS to 0.")
    parser.add_argument('-t', '--type', default='residuals', type=str, choices=['data', 'model', 'residuals'],
                        help="Compute profiles on data, model or residual moment map. DEFAULTS to 'residuals'")
    parser.add_argument('-fontsize', '--fontsize', default=15, type=int, help="Smallest font size in figure. DEFAULTS to 15.")
    parser.add_argument('-snsky', '--show_nsky', default=1, type=int, help="Overlay Nsky axis on round map? DEFAULTS to 1.")
    parser.add_argument('-sxaxis', '--show_xaxis', default=0, type=int, help="Show reference xaxis below round map? DEFAULTS to 1.")

    add_parser_args(
        parser,
        moment=True, kernel=True, channel_id=True, kind=True, sigma=3, surface=True,
        Rinner=1, Router=True, smooth=True, mask_R=True, mask_phi=True,
        show_filaments=True, filament_ids=True, filament_moment=True
    )
    return parser

def _mining_residuals_all(parserobj, prog='residuals+all', description='Show ALL moment map residuals, deprojected onto the sky OR disc reference frame'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-c', '--coords', default='sky', type=str, choices=['disc', 'disk', 'sky'], help="Reference frame in which the maps will be displayed. DEFAULTS to 'sky'.")
    add_parser_args(parser, kernel=True, kind=True, sigma=3, surface=True, Rinner=True, Router=True, smooth=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True)    
    return parser

def _mining_pick(parserobj, prog='pick', description='Use Pick tools. Fold residual maps and identify peak and clustered residuals'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-c', '--clean_thres', default=10, type=float, help="Sigma threshold above which peak residuals will be rejected. DEFAULTS to 10.")
    parser.add_argument('-sp', '--show_peaks', default=1, type=int, help="Show peak residuals on 2D maps. DEFAULTS to 1.")
    parser.add_argument('-sglobal', '--show_global', default=1, type=int, help="Show global peak. DEFAULTS to 1.")
    parser.add_argument('-pk', '--percentage_kepler', default=0, type=int, help="Refer velocity residuals to the local Keplerian rotation. DEFAULTS to 0.")
    parser.add_argument('-clusters', '--clusters', default=0, type=int, help="Make clusters. DEFAULTS to 0.")
    parser.add_argument('-np', '--nphi', default=6, type=int, help="Number of azimuthal clusters. DEFAULTS to 6.")
    parser.add_argument('-nr', '--nr', default=6, type=int, help="Number of radial clusters. DEFAULTS to 6.")
    parser.add_argument('-phimin', '--phimin', default=-85, type=float, help="Minimum azimuth at which peak residuals are considered for the analysis. DEFAULTS to -85 deg.")
    parser.add_argument('-phimax', '--phimax', default=85, type=float, help="Maximum azimuth at which peak residuals are considered for the analysis. DEFAULTS to 85 deg.")    
    parser.add_argument('-rlim', '--rlim', default=-1, type=float, help="Radial limit for 2D plots. If < 0, take the value of -o or -ao set for the radial extent of the analysis region. DEFAULTS to -1.")

    parser.add_argument('-sleg', '--show_legend', default=0, type=int, help="Show markers legend. DEFAULTS to 0.")
    parser.add_argument('-fontsize', '--fontsize', default=MEDIUM_SIZE, type=int, help="Smallest font size in figure. DEFAULTS to %d."%MEDIUM_SIZE)
    parser.add_argument('-snsky', '--show_nsky', default=1, type=int, help="Overlay Nsky axis on round map? DEFAULTS to 1.")
    parser.add_argument('-sxaxis', '--show_xaxis', default=1, type=int, help="Show reference xaxis below round map? DEFAULTS to 1.")        
    parser.add_argument('-stitle', '--show_title', default=1, type=int, help="Show title at the top of the map? DEFAULTS to 1.")
    parser.add_argument('-rlabels', '--rlabels', default=1, type=int, help="Show radial labels on the map? DEFAULTS to 1.")
    parser.add_argument('-azlabels', '--azlabels', default=1, type=int, help="Show azimuthal labels on the map? DEFAULTS to 1.")                
    parser.add_argument('-qcbar', '--quadrant_cbar', default=0, type=int, help="Quadrant for round colorbar. If 0, infer best quadrant. DEFAULTS to 0.")
    
    add_parser_args(
        parser,
        moment=True, kernel=True, channel_id=True, kind=True, surface=True, fold=True, fold_func=True, projection=True, Rinner=3.0, Router=0.9, absolute_Rinner=True, absolute_Router=True,
        colorbar=True, smooth=True, cmap_res=True, clim=True, mask_phi=True, mask_R=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True, writetxt=1, writefits=0
    )
    return parser

def _mining_radial_profiles(parserobj, prog='radprof', description='Extract and show radial profiles from moment maps AND residuals'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-sf', '--savgol_filter', default=0, type=int,
                        help="Apply a Savitzky-Golay filter to smooth out the plotted curves. DEFAULTS to False.")
    parser.add_argument('-vp', '--vphi_discminer', default=1, type=int,
                        help="Subtract model vphi or perfect Keplerian vphi? DEFAULTS to True (i.e. subtract model vphi).")
    parser.add_argument('-vm', '--velocity_method', default='integral', type=str,
                        choices=['integral', 'harmonics'],
                        help="Method used to extract velocity components when -m velocity. DEFAULTS to 'integral'.")
    parser.add_argument('--min-samples', default=6, type=int,
                        help="Minimum annular samples for the harmonics method. DEFAULTS to 6.")
    parser.add_argument('--harmonic-clip', default=5, type=float,
                        help="Iterative clipping threshold in robust sigma units estimated from the MAD; inf disables clipping. DEFAULTS to 5.")
    parser.add_argument('-ig', '--interpgrid', default=1, type=int,
                        help="Use linear grid interpolation for radial/azimuthal profile extraction. DEFAULTS to 1 (use 0 for native grid).")
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, surface=True, writetxt=True, mask_minor=True, mask_major=True, mask_R=True, mask_phi=True,
                    Rinner=True, absolute_Rinner=True, Router=True, absolute_Router=True, sigma=True, smooth=True)
    return parser

def _mining_radial_profiles_wedge(parserobj, prog='radprof+wedge', description='Extract and show radial profiles from moment residuals within specific wedges'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-wedges', '--wedges', nargs='*', default=[-60, 0, 0, 60, 120,  180, -180, -120], type=float, minimum=-180, maximum=180, action=Range,
                        help="Azimuthal boundaries of the wedges where radial profiles will be extracted. USAGE: -wedges 30 40 -60 -40 means two wedges, with boundaries (30, 40) and (-60, -40) deg. DEFAULTS to -60, 0, 0, 60, 120,  180, -180, -120.")
    parser.add_argument('-sf', '--savgol_filter', default=0, type=int,
                        help="Apply a Savitzky-Golay filter to smooth out the plotted curves. DEFAULTS to False.")
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, surface=True, Rinner=True, absolute_Rinner=True, Router=True, absolute_Router=True, sigma=np.inf, smooth=True)
    return parser

def _mining_azimuthal_profiles(parserobj, prog='azimprof', description='Extract and show azimuthal profiles from moment maps OR residuals'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-r', '--radius', default=100, type=float,
                        help="Reference annulus shown as a solid black line. DEFAULTS to 100 au.")
    parser.add_argument('-t', '--type', default='residuals', type=str, choices=['data', 'model', 'residuals'],
                        help="Compute profiles on data, model or residual moment map. DEFAULTS to 'residuals'.")
    parser.add_argument('-ig', '--interpgrid', default=1, type=int,
                        help="Use linear grid interpolation for radial/azimuthal profile extraction. DEFAULTS to 1 (use 0 for native grid).")
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, surface=True, Rinner=True, Router=True, smooth=True, writetxt=True)
    return parser

def _mining_spectra(parserobj, prog='spectra', description='Extract and show line profiles along a specific annulus, every 30 deg'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-r', '--radius', default=200, type=float, help="Annulus where line profiles will be extracted. DEFAULTS to 200 au.")
    parser.add_argument('-f', '--showfit', default=1, type=int, choices=[0, 1], help="Overlay best-fit line profile? DEFAULTS to 1.")
    parser.add_argument('-ch', '--channel_id', default=-1, type=int, help="Id of intensity channel map to show. DEFAULTS to -1 (if -1, show moment map passed through -m flag).")
    parser.add_argument('-phi0', '--phi0', default=0, type=float, help="Starting azimuthal location for line profile extraction. DEFAULTS to 0 deg.")
    parser.add_argument('-np', '--npix', default=0, type=int, help="Number of pixels around central pixel considered for line profile extraction. DEFAULS to 0.")
    parser.add_argument('-t', '--type', default='data', type=str, choices=['data', 'model'], help="Show line profiles from data or model? DEFAULTS to 'data'.")
    parser.add_argument('-scontours', '--show_contours', default=1, type=int, help="Overlay contours. DEFAULTS to 1.")    
    add_parser_args(parser, moment='peakintensity', kernel=True, kind=True, smooth=True, planck=True, cmap_mom=True, vmin=True, vmax=True)
    return parser

def _mining_mirror_spectra(parserobj, prog='mirrorspectra', description='Extract and show line profiles around a pixel and from the mirror location on the other side of the disc'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-dpix', '--dpix', default=1, type=int, help="Number of pixels around the central one to get spectra. Defaults to 1, i.e. 3x3 window.")
    parser.add_argument('-u', '--units', default='K', type=str, choices=['K', 'Jy'],
                        help="Intensity units of the input cube; relevant for figure labels and scale. Defaults to 'K'.")
    add_parser_args(
        parser,
        moment='peakintensity', channel_id=True, kernel=True, surface=True, Rinner=True, Router=0.95, cmap_mom=True, vmin=True, vmax=True,
        mask_R=True, mask_phi=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_intensdistrib(parserobj, prog='intensdistrib', description='Extract and display the intensity distribution of pixels within selected radial regions'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-annuli', '--annuli', nargs='*', default=[90, 110], type=float,
                        help='Radial boundaries of the annuli from which the intensity distribution will be extracted. USAGE: -annuli 0 40 70 90 defines two annuli with boundaries (0, 40) and (70, 90) au. DEFAULTS to [90, 110].')
    parser.add_argument('-wedges', '--wedges', nargs='*', default=[], type=float, minimum=-180, maximum=180, action=Range,
                        help="Azimuthal boundaries (per annulus). Define as many as there are annuli. If empty, the full azimuth is used for all annuli. USAGE: -wedges 30 40 -60 -40 defines two wedges with boundaries (30, 40) and (-60, -40) deg. DEFAULTS to [].")
    parser.add_argument('-r0', '--r0', nargs='*', default=[], type=float, help="Reference radial coordinate for annuli (in au), relative to the disc frame. If empty, take 0 for all annuli. DEFAULTS to [].")    
    parser.add_argument('-phi0', '--phi0', nargs='*', default=[], type=float, help="Reference azimuthal coordinate for annuli (in deg), relative to the disc frame. If empty, take 0 for all annuli. DEFAULTS to [].")
    parser.add_argument('-spectra', '--spectra', nargs='*', default=[], type=int, help="Ids of spectra to be plotted in a separate subpanel, corresponding to the input analysis regions. DEFAULTS to [].")
    parser.add_argument('-ndraws', '--ndraws', default=500, type=int, help="Number of random spectra selected from each region for plotting (if < 0, consider all spectra within the bin). DEFAULTS to 500.")
    parser.add_argument('-stat', '--stat', default='nanmedian', type=str, help="Statistic used to stack the line profiles (e.g. median, mean, max, nanmedian). DEFAULTS to 'nanmedian'")
    parser.add_argument('-binsperchan', '--binsperchan', default=1, type=float, help="Number of bins per channel width for spectral binning. DEFAULTS to 1.")    
    
    parser.add_argument('-colors', '--colors', nargs='*', default=[], type=str, help="Color of the plotted distribution, per annulus. If empty, take 'black' for all annuli. DEFAULTS to [].")
    parser.add_argument('-lw', '--linewidths', nargs='*', default=[], type=float, help="Linewidth of the distribution curve, per annulus. If empty, take '1.5' for all annuli. DEFAULTS to [].")    

    parser.add_argument('-clim', '--clim', default=0, type=int, help="Colorbar max limit for reference moment map in m/s. If 0, take parfile.json custom limit. DEFAULTS to 0.")
    parser.add_argument('-fontsize', '--fontsize', default=MEDIUM_SIZE, type=int, help="Smallest font size in figure. DEFAULTS to %d."%MEDIUM_SIZE)
    parser.add_argument('-snsky', '--show_nsky', default=1, type=int, help="Overlay Nsky axis on round map? DEFAULTS to 1.")
    parser.add_argument('-sxaxis', '--show_xaxis', default=1, type=int, help="Show reference xaxis below round map? DEFAULTS to 1.")
    parser.add_argument('-stitle', '--show_title', default=1, type=int, help="Show title at the top of the map? DEFAULTS to 1.")    
    
    add_parser_args(
        parser,
        sigma=4, moment='velocity', kernel=True, channel_id=True, surface=True, projection=True, smooth=True,
        Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True, cmap_mom=True, vmin=True, vmax=True,
        colorbar=True, mask_R=True, mask_phi=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_stack(parserobj, prog='stack', description='Azimuthally stack line profiles across the disc radial extent'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-binsperbeam', '--binsperbeam', default=4, type=float, help="Number of bins per beam size for radial line stacking. DEFAULTS to 4.")
    parser.add_argument('-binsperchan', '--binsperchan', default=2, type=float, help="Number of bins per channel width for spectral binning. DEFAULTS to 2.")    
    parser.add_argument('-ndraws', '--ndraws', default=-1, type=int, help="Number of random spectra selected from each bin. DEFAULTS to -1 (i.e. consider all spectra within the bin).")
    parser.add_argument('-annuli', '--annuli', nargs='*', default=[], type=float,
                        help='If provided, perform stacking within the specified annuli. USAGE: -annuli 0 40 70 90 defines two annuli with boundaries (0, 40) and (70, 90) au. DEFAULTS to [].')
    parser.add_argument('-wedges', '--wedges', nargs='*', default=[], type=float, minimum=-180, maximum=180, action=Range,
                        help="If provided, perform stacking within the specified wedges. Define as many as there are annuli. If empty, the full azimuth is used for all annuli. USAGE: -wedges 30 40 -60 -40 defines two wedges with boundaries (30, 40) and (-60, -40) deg. DEFAULTS to [].")

    parser.add_argument('-keplerian', '--keplerian', default=0, type=int, choices=[0, 1, 2],
                        help="Use data rotation curve (0), pure Keplerian (1), or discminer model Keplerian (2) profile to stack the lines. DEFAULTS to 0.")
    parser.add_argument('-writespectra', '--writespectra', default=0, type=int, choices=[0, 1],
                        help="Write the exact sampled background spectra into one text file per annulus under stacked_spectra_keplerianX/? DEFAULTS to 0.")
    parser.add_argument('-jansky', '--jansky', default=0, type=int, choices=[0, 1],
                        help="Stack in Rayleigh-Jeans K (0, default), or use mJy/beam for per-beam flux cubes and native units for other cubes (1).")
    parser.add_argument('-stat', '--stat', default='nanmedian', type=str, help="Statistic used to stack the line profiles (e.g. median, mean, max, nanmedian). DEFAULTS to 'nanmedian'")
    parser.add_argument('-vlim', '--vlim', default=4.1, type=float, help="Velocity xlim in km/s. DEFAULTS to 4.1.")
    parser.add_argument('-logscale', '--logscale', default=0, type=int, help="Set x and y axes to be logarithmic (via ax.set_yscale('symlog', linthresh=1e-2))? DEFAULTS to 0.")
    
    parser.add_argument('-cmap', '--cmap', default='cmr.rainforest', type=str, help="Colormap for the radial coordinate of the stacked spectra. DEFAULTS to 'cmr.rainforest'.")    
    parser.add_argument('-fontsize', '--fontsize', default=MEDIUM_SIZE, type=int, help="Smallest font size in figure. DEFAULTS to %d."%MEDIUM_SIZE)
    parser.add_argument('-snsky', '--show_nsky', default=1, type=int, help="Overlay Nsky axis on round map? DEFAULTS to 1.")
    parser.add_argument('-sxaxis', '--show_xaxis', default=1, type=int, help="Show reference xaxis below round map? DEFAULTS to 1.")
    parser.add_argument('-stitle', '--show_title', default=1, type=int, help="Show title at the top of the map? DEFAULTS to 1.")    
    
    add_parser_args(
        parser,
        jansky=False, sigma=4, moment='velocity', kernel=True, channel_id=True, surface=True, projection=True, smooth=True,
        Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True, cmap_res=True, clim=True,
        colorbar=True, mask_R=True, mask_phi=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_stackcube(parserobj, prog='stackcube', description='Make stacked cube with lines shifted to their centroid velocity'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-keplerian', '--keplerian', default=0, type=int, choices=[0,1,2], help="Use data rotation curve (0), pure Keplerian (1), or discminer model Keplerian (2) profile to stack the lines. DEFAULTS to 0.")    
    parser.add_argument('-binsperchan', '--binsperchan', default=1, type=float, help="Number of bins per channel width for spectral binning. DEFAULTS to 1.")    
    add_parser_args(parser, surface=True, Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True)
    return parser

def _mining_avg_velocity(parserobj, prog='avgvel', description='Make axisymmetric data-derived velocity moment maps'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-pf', '--profile-prefix', default='radial_profile_velocity', type=str,
                        help="Filename prefix of radial velocity profiles. DEFAULTS to 'radial_profile_velocity'.")
    parser.add_argument('-o', '--overwrite', default=1, type=int, choices=[0, 1],
                        help="Overwrite existing averaged velocity FITS products? DEFAULTS to 1.")
    add_parser_args(
        parser,
        kernel=True,
        kind=True,
        surface=True,
        jansky=False, #Turn off options that are enforced or not relevant
        show_output=False,
        show_block=False,
        writefits=False,
    )
    return parser

def _mining_destackcube(parserobj, prog='destackcube', description='Undo stacked cube with lines shifted to their original centroid velocity'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument(
        'stackcube',
        type=str,
        help='Input processed stacked cube to destack, with shape (nchan, ny, nx).',
    )
    parser.add_argument(
        '-output', '--output',
        default=None,
        help='Output FITS filename. Default: destacked_<stackcube>.fits',
    )
    parser.add_argument(
        '-refcube', '--refcube',
        default=None,
        help=(
            'Reference unstacked cube that defines the output velocity grid and header. '
            'DEFAULT: cube_data_<tag>_convtb.fits from parfile.json.'
        ),
    )
    parser.add_argument('-keplerian', '--keplerian', default=0, type=int, choices=[0,1,2], help="Use data rotation curve (0), pure Keplerian (1), or discminer model Keplerian (2) profile to destack the lines. DEFAULTS to 0.")        
    parser.add_argument('-binsperchan', '--binsperchan', default=1, type=float, help="Number of bins per channel width for spectral binning. DEFAULTS to 1.")    
    add_parser_args(parser, surface=True, Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True)
    return parser

def _mining_channels_peakint(parserobj, prog='channels+peakint', description='Show Data vs Model channel maps, peak intensities, and residuals'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-nc', '--nchans', default=5, type=int, help="Number of channels to plot")
    parser.add_argument('-st', '--step', default=4, type=int, help="Plot every #step channels")
    add_parser_args(parser, sigma=3, moment='peakintensity', kernel=True, channel_id=True, kind=True, surface=True, smooth=True, cmap_mom=True, vmin=True, vmax=True, Rinner=True, Router=1.0)
    return parser

def _mining_isovelocities(parserobj, prog='isovelocities', description='Show Data vs Model isovelocity contours'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    add_parser_args(
        parser,
        moment=True, kernel=True, channel_id=True, kind=True, surface=True, projection=True, Rinner=True, Router=0.95, absolute_Rinner=True, absolute_Router=True, smooth=True,
        show_continuum=True, show_filaments=True, spiral_ids=True, spiral_type=True, spiral_moment=True,
        mask_R=True, mask_phi=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords=True
    )
    return parser

def _mining_pv_diagram(parserobj, prog='pv', description='Show PV diagram extracted along a specific axis'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-pvphi', '--pvphi', default=0.0, type=float, help="Azimuth of the axis along which the PV diagram is to be extracted. DEFAULTS to 0 deg.")
    add_parser_args(parser, moment='peakintensity', kernel=True, channel_id=True, kind=True, surface=True, smooth=True, cmap_mom=True, vmin=True, vmax=True, Rinner=True, Router=1)
    return parser

def _mining_attributes(parserobj, prog='attributes', description='Show model attributes (z, v, I, Lw) as a function of radius'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    add_parser_args(parser)
    return parser

def _mining_gradient(parserobj, prog='gradient', description='Show peak, radial AND/OR azimuthal gradient from residual maps'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-gt', '--threshold', default=2, type=float, help="Minimum gradient value a peak must have to be taken into account. DEFAULTS to 2 (m/s/au).")
    parser.add_argument('-sp', '--show_peaks', default=1, type=int, help="Show peak gradients on 2D maps. DEFAULTS to 1.")
    parser.add_argument('-sleg', '--show_legend', default=0, type=int, help="Show markers legend. DEFAULTS to 0.")
    parser.add_argument('-fontsize', '--fontsize', default=MEDIUM_SIZE, type=int, help="Smallest font size in figure. DEFAULTS to %d."%MEDIUM_SIZE)
    parser.add_argument('-stitle', '--show_title', default=1, type=int, help="Show title at the top of the map? DEFAULTS to 1.")    
    add_parser_args(parser, moment=True, kernel=True, channel_id=True, kind=True, surface=True, Rinner=True, absolute_Rinner=True, Router=True, absolute_Router=True,
                    gradient=True, smooth=True, cmap_res=True, clim=True, radius_planet=True, phi_planet=True, label_planet=True, input_coords='disc')
    return parser

def _mining_parcube(parserobj, prog='parcube', description='Show cube reconstructed from fit parameters vs data cube'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-t', '--type', default='data', type=str, choices=['data', 'model'],
                        help="Show 'data' or 'model' reconstructed cube. DEFAULTS to 'data'.")    
    add_parser_args(parser, kernel=True, kind=True, surface='both')
    return parser

def _mining_parfile(parserobj, prog='parfile', description='Create a JSON parameter file from a fit log and prepare_data.py, or model folders sampled from an emcee backend'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument('-dir_log', '--dir_log', default='./', type=str, help="Directory where the input log_pars file is located. DEFAULTS to './'")
    parser.add_argument('-dir_data', '--dir_data', default='./', type=str, help="Directory where the input datacube.fits is located. DEFAULTS to './'")
    parser.add_argument('-dir_model', '--dir_model', default='./', type=str, help="Directory where model files will be stored. DEFAULTS to './', or 'model_samples' in backend mode.")
    parser.add_argument('-f', '--log_file', default='', type=str, help="Input log_pars JSON or legacy text file. If omitted, select a default log in --dir_log, otherwise the log with the most steps, preferring JSON when step counts match.")
    parser.add_argument('--backend', default=None, help="Optional emcee HDF5 backend. Create one model folder per selected draw; --log_file supplies the complete parameter template.")
    parser.add_argument('--nsamples', default=100, type=int, help="Number of backend draws selected without replacement. DEFAULTS to 100.")
    parser.add_argument('--nfrac', default=0.1, type=float, help="Final fraction of completed backend steps to sample, in (0, 1]. DEFAULTS to 0.1.")
    parser.add_argument('--seed', default=12345, type=int, help="Random seed for backend selection. DEFAULTS to 12345.")
    parser.add_argument('-p', '--prepare_data', default='prepare_data.py', type=str, help="Script employed to clip and downsample the cube of interest. DEFAULTS to prepare_data.py.")
    parser.add_argument('-j', '--json_file', default='parfile.json', type=str, help="Name of output JSON file. DEFAULTS to parfile.json.")
    parser.add_argument('-fd', '--file_data', default='', type=str, help="If empty, try to infer the input datacube.fits from prepare_data.py. DEFAULTS to empty.")
    parser.add_argument('-ic', '--image-center', dest='image_center', default=0, type=int, choices=[0, 1], help="Write full fit/prototype image-centre provenance to image_center.json. DEFAULTS to 0.")
    parser.add_argument('-o', '--overwrite', default=1, type=int, help="overwrite if parfile.json exists. DEFAULTS to 1.")
    parser.add_argument('-r', '--reset', default=0, type=int,
                        help="If (1) AND --overwrite, rewrite parfile.json. If (0) AND --overwrite, forward 'custom' dictionary, and rewrite metadata and model parameters only. DEFAULTS to 0.")
    parser.add_argument('-d', '--download_cube', default=0, type=int, help="Download reduced ready-to-use cube from the NRAO server (valid for exoALMA data). DEFAULTS to 0.")
    add_parser_args(parser)
    return parser

def _mining_prepare(parserobj, prog='prepare', description='Generate prepare_data.py + preview of suggested spatial and spectral clipping (Beta)'):
    parser = _check_and_return_parser(parserobj, prog=prog, description=description)
    parser.add_argument("-fd", "--file_data", required=True, help="Base path to the datacube") #Required
    parser.add_argument("-dpc", "--dpc", type=float, required=True, help="Distance in parsecs") #Required

    parser.add_argument("-p", "--prepare_data", default="prepare_data.py", help="Output prepare_data file name.")
    # A sigma=2 seems to be better at capturing the projected morphology of diffuse outer discs (e.g. HD163296 HCN 3-2)
    parser.add_argument("-si", "--k-sigma-peak", type=float, default=2.0, help="Threshold strength for peak map mask.")    
    parser.add_argument("-isign", "--incl-sign", type=int, choices=[-1,1], default=1,
                        help="Inclination sign. Positive means that the near side of the disc lies to the North on the sky, assuming the disc's major axis is aligned with the x-axis.")
    parser.add_argument("-vsign", "--vel-sign", type=int, choices=[-1,1], default=1, help="Rotation direction. Positive means clockwise.")
    
    parser.add_argument("--clip-factor", type=float, default=1.5, help="× robust projected semi-axis for spatial half-size.")
    parser.add_argument("--spatial-multiple", type=int, default=30, help="Round half-size up to this multiple (px).")
    parser.add_argument("--min-pixels", type=int, default=50, help="Min pixels to accept a footprint.")
    parser.add_argument("--extent-quantile", type=float, default=99, help="Percentile for semi-axes.")
    parser.add_argument("--winsor-top-pct", type=float, default=2.0, help="Upper-tail winsorization percent (0–10 recommended).")
    parser.add_argument("--core-frac", type=float, default=0.90, help="Fraction of mask area to keep as interior core (0.8–0.95).")
    parser.add_argument("--spectral-box-frac", type=float, default=0.25, help="Fraction of (2*npix) for the central spectral box width.")
    parser.add_argument("--snr-min-spec", type=float, default=3.0, help="SNR cutoff for spectral window detection (inside the box).")
    parser.add_argument("--smooth-spec", type=int, default=5, help="Boxcar width for per-channel SNR smoothing.")
    parser.add_argument("--empty-pad", type=int, default=10, help="Desired empty channels at both spectral ends.")
    parser.add_argument("--preview", default="prepare_data_preview.png", help="Preview PNG file name.")
    parser.add_argument(
        "--ds-choice",
        choices=["largest", "smallest"],
        default="largest",
        help="When picking MCMC downsample factor (npix/ds with final size in [50,100]), choose the largest or smallest valid ds.",
    )

    add_parser_args(parser)
    return parser
    

_mining_parser_func = {
    'parfile': _mining_parfile,    
    'channels': _mining_channels,
    'moments1d': _mining_moments1d,
    'moments2d': _mining_moments2d,
    'prepare': _mining_prepare,            
    'parcube': _mining_parcube,
    'channels+peakint': _mining_channels_peakint,    
    'attributes': _mining_attributes,
    'radprof': _mining_radial_profiles,
    'radprof+wedge': _mining_radial_profiles_wedge,    
    'azimprof': _mining_azimuthal_profiles,    
    'spectra': _mining_spectra,
    'mirrorspectra': _mining_mirror_spectra,        
    'moment+residuals': _mining_moment_residuals,
    'moment+offset': _mining_moment_offset,
    'canvas3d': _mining_canvas_3d,
    'residuals+deproj': _mining_residuals_deproj,
    'residuals+all': _mining_residuals_all,
    'pick': _mining_pick,
    'gradient': _mining_gradient,
    'isovelocities': _mining_isovelocities,
    'filaments': _mining_residuals_filaments,
    'filaments+vz': _mining_filaments_vz,    
    'pv': _mining_pv_diagram,
    'skewkurt': _mining_skewkurt,
    'intensdistrib': _mining_intensdistrib,
    'stack': _mining_stack,
    'avgvel': _mining_avg_velocity,
    'stackcube': _mining_stackcube,
    'destackcube': _mining_destackcube
}

scripts = {
    'parfile': 'make_parfile.py',
    'channels': 'make_channels.py',
    'moments1d': 'make_single_moments.py',
    'moments2d': 'make_double_moments.py',
    'prepare': 'make_prepare_data.py',        
    'parcube': 'show_parcube.py',        
    'channels+peakint': 'plot_channels+peakint.py',    
    'attributes': 'plot_attributes_model.py',
    'radprof': 'plot_radial_profiles.py',
    'radprof+wedge': 'plot_radial_profiles+wedge.py',    
    'azimprof': 'plot_azimuthal_profiles.py',    
    'spectra': 'plot_spectra.py',
    'mirrorspectra': 'plot_mirror_spectra.py',        
    'moment+residuals': 'plot_moment+residuals.py',
    'moment+offset': 'plot_moment+offset.py',
    'canvas3d': 'plot_canvas_3d.py',
    'residuals+deproj': 'plot_residuals+deproj.py',
    'residuals+all': 'plot_residuals+all.py',
    'pick': 'plot_peak_residuals.py',
    'gradient': 'plot_gradient.py',
    'isovelocities': 'plot_isovelocities.py',
    'filaments': 'plot_residuals+filaments.py',
    'filaments+vz': 'plot_filaments+vz.py',        
    'pv': 'plot_pv_diagram.py',
    'skewkurt': 'make_skewkurt_moments.py',
    'intensdistrib': 'plot_intensity_distribution.py',
    'stack': 'plot_stack.py',
    'avgvel': 'make_avg_velocity.py',
    'stackcube': 'make_stackcube.py',
    'destackcube': 'make_destackcube.py'    
}

#<----------------------

#*********************************
#PARSE ARGUMENTS AND CALL SCRIPTS
#*********************************
def main():
    parser = argparse.ArgumentParser(description="****>Run mining analysis scripts<****")
    subparsers = parser.add_subparsers(dest='make', help="Select a subscript to run.")

    for key in scripts:
        _mining_parser_func[key](subparsers) #Append subparsers

    from discminer.pca.cli import add_pca_parser
    add_pca_parser(subparsers)

    args = parser.parse_args()
    _adjust_args(args)
    options = argparse.Namespace(**vars(args)) #Organised set of arguments passed as globals to the script

    if args.make == 'pca':
        from discminer.pca.cli import run_from_namespace
        return run_from_namespace(options)
    elif args.make in scripts:
        script_path = os.path.join(path_mining, scripts[args.make])
        script_args = {k: v for k, v in vars(args).items() if v is not None and k not in ('make',)}
        
        print(f"Running {script_path} with arguments {script_args}")

        #Run the selected script, passing the arguments as globals
        runpy.run_path(script_path, init_globals={'args': options} )
        
    else:
        print("Please specify a valid subcommand. Use -h for help.")

        
def add_parser_args(parser,
                    show_output=True, show_block=True,
                    moment=False, kernel=False,
                    channel_id=False, 
                    surface=False, smooth=False,
                    Rinner=False, Router=False, absolute_Rinner=False, absolute_Router=False,
                    kind=False, projection=False,
                    planck=False, jansky=0,
                    sigma=False,
                    mask_minor=False, mask_major=False, 
                    mask_phi=False, mask_R=False,
                    fold=False, fold_func=False,
                    writetxt=False, writefits=True,
                    gradient=False,
                    colorbar=False,
                    cmap_mom=False, vmin=False, vmax=False,
                    cmap_res=False, clim=False, 
                    show_continuum=False, show_filaments=False,
                    spiral_ids=False, spiral_type=False, spiral_moment=False,
                    filament_ids=False, filament_moment=False,
                    radius_planet=False, phi_planet=False, label_planet=False, input_coords=False,
):

    def set_default(val, default):
        if isinstance(val, bool):
            return default
        else:
            return val

    ALLOWED_MOMENTS = ['velocity', 'linewidth', 'lineslope', 'peakint', 'peakintensity', 'v0r', 'v0phi', 'v0z', 'v0all', 'vr_leftover', 'delta_velocity', 'delta_meanvelocity', 'delta_medianvelocity', 'delta_linewidth', 'delta_peakintensity', 'reducedchi2', 'skewness', 'kurtosis', 'skewkurt', 'bluewidth', 'redwidth', 'bluered', 'continuum']

    def choices_or_fits(value):
        if value in ALLOWED_MOMENTS:
            return value
        
        if value.lower().endswith('.fits'):
            return value
        
        choices_str = ", ".join(f"'{c}'" for c in sorted(ALLOWED_MOMENTS))
        raise argparse.ArgumentTypeError(
            f"invalid choice: '{value}' (choose from {choices_str} or provide a '.fits' file)"
        )

    display_moments = f"{{{','.join(sorted(ALLOWED_MOMENTS))}, *.fits}}"

    if moment is not False:
        d0 = set_default(moment, 'velocity')
        parser.add_argument('-m', '--moment', default=d0, type=choices_or_fits,
                            metavar=display_moments,
                            help="Type of moment map to analyse. DEFAULTS to '%s'."%d0)

    if channel_id is not False:
        d0 = set_default(channel_id, '')
        parser.add_argument('-ch', '--channel_id', default=0, type=int, help="Index of the channel map to show. DEFAULTS to 0.")
    
    if kernel is not False:
        d0 = set_default(kernel, 'gaussian')
        parser.add_argument('-k', '--kernel', default=d0, type=str,
                            choices=['gauss', 'gaussian', 'bell', 'quadratic', 'dgauss', 'doublegaussian', 'dbell', 'doublebell'],
                            help="Kernel used for line profile fit and calculation of moment maps. DEFAULTS to '%s'."%d0)
        
    if kind is not False:
        d0 = set_default(kind, 'mask')
        parser.add_argument('-ki', '--kind', default=d0, type=str, choices=['mask', 'sum'],
                            help="Method for merging upper and lower surface kernel profiles. DEFAULTS to '%s'."%d0)
        
    if surface is not False:
        d0 = set_default(surface, 'upper')
        parser.add_argument('-s', '--surface', default=d0, type=str,
                            choices=['up', 'upper', 'low', 'lower', 'both'],
                            help="Use upper or lower surface moment map. DEFAULTS to '%s'."%d0)
    
    if show_continuum is not False:
        d0 = set_default(show_continuum, 'none')
        parser.add_argument('-sc', '--show_continuum', default=d0, type=str,
                            choices=['none', 'all', 'band7', 'scattered'],
                            help="Which continuum map to show. DEFAULTS to '%s'."%d0)

    if show_filaments is not False:
        d0 = set_default(show_filaments, 0)
        parser.add_argument('-sf', '--show_filaments', default=d0, type=int,
                            choices=[0, 1],
                            help="Make and show filaments? DEFAULTS to '%s'."%d0)        
    if show_output is not False:
        d0 = set_default(show_output, 1)
        parser.add_argument('-so', '--show_output', default=d0, type=int,
                            choices=[0, 1],
                            help="Show output plots? DEFAULTS to '%s'."%d0)        

    if show_block is not False:
        d0 = set_default(show_block, 1)
        parser.add_argument('-sb', '--show_block', default=d0, type=int,
                            choices=[0, 1],
                            help="Block ipython session when a figure is displayed? DEFAULTS to '%s'."%d0)        
        
    if mask_minor is not False:
        d0 = set_default(mask_minor, 30.0)
        parser.add_argument('-b', '--mask_minor', default=d0, type=float,
                            help="+- azimuthal mask around disc minor axis for calculation of vphi and vz velocity components. DEFAULTS to %.1f deg."%d0)

    if mask_major is not False:
        d0 = set_default(mask_major, 30.0)
        parser.add_argument('-a', '--mask_major', default=d0, type=float,
                            help="+- azimuthal mask around disc major axis for calculation of vR velocity component. DEFAULTS to %.1f deg."%d0)

    if mask_phi is not False:
        d0 = set_default(mask_phi, [])
        parser.add_argument('-mask_phi', '--mask_phi', nargs='*', default=d0, type=float, help="Azimuthal boundaries of mask(s) to apply to data and model products. FORMAT: -mask_phi 30 40 -60 -40 means two masks, with boundaries (30, 40) and (-60, -40) deg. DEFAULTS to [].")

    if mask_R is not False:
        d0 = set_default(mask_R, [])
        parser.add_argument('-mask_R', '--mask_R', nargs='*', default=d0, type=float, help="Radial boundaries of mask(s) to apply to data and model products. FORMAT: -mask_R 50 75 30 60 means two masks, with boundaries (50, 75) and (30, 60) au . DEFAULTS to [].")                

    if fold is not False:
        d0 = set_default(fold, 'absolute')        
        parser.add_argument('-f', '--fold', default=d0, type=str,
                            choices=['absolute', 'standard'],
                            help="if moment=velocity, fold absolute or standard velocity residuals. DEFAULTS to '%s'."%d0)

    if fold_func is not False:
        d0 = set_default(fold_func, 'subtract')        
        parser.add_argument('-ff', '--fold_func', default=d0, 
                            help="Operation applied when folding around the disc minor axis. Must be the name of a NumPy function that takes two positional arguments (e.g. 'add' would be used as np.add(x1,x2)). DEFAULTS to '%s'."%d0)
        
    if projection is not False:
        d0 = set_default(projection, 'cartesian')                
        parser.add_argument('-p', '--projection', default=d0, type=str,
                            choices=['cartesian', 'polar'],
                            help="Project residuals onto a cartesian or a polar map. DEFAULTS to '%s'."%d0)

    if planck is not False:
        d0 = set_default(planck, 0)                
        parser.add_argument('-planck', '--planck', default=d0, type=int,
                            choices=[0, 1],
                            help="Use full Planck's law to convert Jy/bm to K. DEFAULTS to 0 (i.e. assume RJ).")

    if jansky is not False:
        d0 = set_default(jansky, 0)                
        parser.add_argument('-jansky', '--jansky', default=d0, type=int,
                            choices=[0, 1],
                            help="Use native Jy/beam, Jy/arcsec or Jy/pixel units. DEFAULTS to 0 (i.e. use K units).")
        
    if writetxt is not False:
        d0 = set_default(writetxt, 1)                
        parser.add_argument('-w', '--writetxt', default=d0, type=int,
                            choices=[0, 1],
                            help="Write output into txt file(s)? DEFAULTS to %d."%d0)

    if writefits is not False:
        d0 = set_default(writefits, 0)                
        parser.add_argument('-wf', '--writefits', default=d0, type=int,
                            choices=[0, 1],
                            help="Write output into fits file(s)? DEFAULTS to %d."%d0)
        
    if Rinner is not False:
        d0 = set_default(Rinner, 1.0)                        
        parser.add_argument('-i', '--Rinner', default=d0, type=float,
                            help="Number of beams to mask out from the disc inner region. DEFAULTS to %.2f."%d0)

    if absolute_Rinner is not False:
        d0 = set_default(absolute_Rinner, -1)
        parser.add_argument('-ai', '--absolute_Rinner', default=d0, type=float,
                            help="If >= 0, assume this absolute value instead of Rinner to set the inner radius of the analysis domain. DEFAULTS to -1.")
        
    if Router is not False:
        d0 = set_default(Router, 0.98)                
        parser.add_argument('-o', '--Router', default=d0, type=float,
                            help="Fraction of Rout to consider as the disc outer radius for the analysis. DEFAULTS to %.2f."%d0)

    if absolute_Router is not False:
        d0 = set_default(absolute_Router, -1)
        parser.add_argument('-ao', '--absolute_Router', default=d0, type=float,
                            help="If >= 0, assume this absolute value instead of Router to set the outer radius of the analysis domain. DEFAULTS to -1.")
                
    if sigma is not False:
        d0 = set_default(sigma, 5)                
        parser.add_argument('-si', '--sigma', default=d0, type=float,
                            help="Mask out pixels with values below sigma threshold. DEFAULTS to %.1f."%d0)

    if gradient is not False:
        d0 = set_default(gradient, 'r')
        parser.add_argument('-g', '--gradient', default=d0, type=str, choices=['peak', 'r', 'phi'],
                            help="Coordinate along which the gradient will be computed. If 'peak', the maximum gradient is computed. DEFAULTS to '%s'."%d0)

    if colorbar is not False:
        d0 = set_default(colorbar, 1)
        parser.add_argument('-cbar', '--colorbar', default=d0, type=int, help="Show colorbar. DEFAULTS to %d."%d0)        

    if cmap_mom is not False:
        d0 = set_default(cmap_mom, None)
        parser.add_argument('-cmap_mom', '--cmap_mom', default=d0, type=str,
                            help=f"Colormap for the moment map plot. DEFAULTS to {d0} (use Discminer default).")
        
    if vmin is not False:
        d0 = set_default(vmin, None)
        parser.add_argument('-vmin', '--vmin', default=d0, type=float,
                            help=f"Minimum colorbar limit for the moment map plot. DEFAULTS to {d0} (infer from parfile.json).")

    if vmax is not False:
        d0 = set_default(vmax, None)
        parser.add_argument('-vmax', '--vmax', default=d0, type=float,
                            help=f"Maximum colorbar limit for the moment map plot. DEFAULTS to {d0} (infer from parfile.json).")

    if cmap_res is not False:
        d0 = set_default(cmap_res, None)
        parser.add_argument('-cmap_res', '--cmap_res', default=d0, type=str,
                            help=f"Colormap for the residuals plot. DEFAULTS to {d0} (use Discminer default).")
        
    if clim is not False:
        d0 = set_default(clim, None)
        parser.add_argument('-clim', '--clim', default=d0, type=float,
                            help=f"Min/Max colorbar limit for the residuals plot. DEFAULTS to {d0} (infer from parfile.json).")
        
    if smooth is not False:
        d0 = set_default(smooth, 0.0)
        parser.add_argument('-sm', '--smooth', default=d0, type=float,
                            help="Smooth up moment_data using scipy.ndimage gaussian_filter? DEFAULTS to %.1f (characteristic size of smoothing kernel in pixels)."%d0)        

    if spiral_ids is not False:
        d0 = set_default(spiral_ids, [])
        parser.add_argument('-spids', '--spiral_ids', nargs='*', default=d0, type=int, help="Which filament should be fitted with a spiral function. Spirals are overlaid on the map and their best-fit parameters are saved into a txt file. FORMAT: -spids 1 3 -2. DEFAULTS to [].")

    if spiral_type is not False:
        d0 = set_default(spiral_type, 'linear')        
        parser.add_argument('-sptype', '--spiral_type', default=d0, choices=['linear', 'log'], help="Type of spiral functional form to fit filaments. DEFAULTS to %s."%d0)

    if spiral_moment is not False:
        d0 = set_default(spiral_moment, 'velocity')        
        parser.add_argument('-spmom', '--spiral_moment', default=d0, choices=['velocity', 'linewidth', 'peakint', 'peakintensity'], help="Moment map from which spirals were extracted. DEFAULTS to %s."%d0)        

    if filament_ids is not False:
        d0 = set_default(filament_ids, [])
        parser.add_argument('-filids', '--filament_ids', nargs='*', default=d0, type=int, help="Filament(s) to be shown. FORMAT: -filids 1 3 -2. DEFAULTS to [].")

    if filament_moment is not False:
        d0 = set_default(filament_moment, 'velocity')        
        parser.add_argument('-filmom', '--filament_moment', default=d0, choices=['velocity', 'linewidth', 'peakint', 'peakintensity'], help="Moment map from which filament(s) were extracted. DEFAULTS to %s."%d0)        

    if radius_planet is not False:
        d0 = set_default(radius_planet, [])                
        parser.add_argument('-rp', '--rp', nargs='*', default=d0, type=float, help="Mark radial location of planet(s) in au. DEFAULTS to [].")

    if phi_planet is not False:
        d0 = set_default(phi_planet, [])                
        parser.add_argument('-phip', '--phip', nargs='*', default=d0, type=float, help="Mark azimuthal location of planet(s) in degrees. DEFAULTS to [].")
        
    if label_planet is not False:
        d0 = set_default(label_planet, [])                
        parser.add_argument('-labelp', '--labelp', nargs='*', default=d0, type=str, help="Add label(s) centred on the planet(s) marker. DEFAULTS to [].")

    if input_coords is not False:
        d0 = set_default(input_coords, 'disc')
        parser.add_argument('-input_coords', '--input_coords', default=d0, type=str,
                            choices=['sky', 'disc', 'disk'],
                            help="Reference frame of the input planet coordinates. If 'sky', -rp must be the projected distance of the planet in arcsecs and -phip the Position Angle of the planet measured from the North. If 'disc' or 'disk', -rp must be the orbital radius of the planet in au and -phip the azimuthal location measured from the disc x axis. DEFAULTS to '%s'."%d0)

        
def _adjust_args(args):
    try:
        if args.moment=='peakint':
            args.moment = 'peakintensity'
    except AttributeError:
        pass

    try:
        if args.spiral_moment=='peakint':
            args.spiral_moment = 'peakintensity'
    except AttributeError:
        pass
    
    try:
        if args.surface=='up':
            args.surface = 'upper'
    except AttributeError:
        args.surface = 'upper'

    try:
        if args.surface=='low':
            args.surface = 'lower'
    except AttributeError:
        args.surface = 'upper'

    try:
        if args.kernel=='gauss':
            args.kernel = 'gaussian'
    except AttributeError:
        args.kernel = 'gaussian'
    
    try:
        if args.kernel=='dgauss':
            args.kernel = 'doublegaussian'
    except AttributeError:
        args.kernel = 'gaussian'

    try:
        if args.kernel=='dbell':
            args.kernel = 'doublebell'
    except AttributeError:
        args.kernel = 'gaussian'

    try:
        if args.fold_func:
            args.fold_func = getattr(np, args.fold_func)
    except AttributeError:
        pass
        
if __name__ == '__main__':
    main()

    
