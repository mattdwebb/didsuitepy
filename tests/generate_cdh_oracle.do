version 16
set type double
args upstream_path
local root "."
adopath ++ "`upstream_path'"
which gtools
mata: mata mlib index
tempname out
postfile `out' str20 design byte adjusted effects deletion double estimate double native_se using "cdh_generated.dta", replace
foreach design in common staggered single_cohorts {
    forvalues adjusted=0/1 {
        forvalues effects=1/3 {
            forvalues deletion=0/8 {
                import delimited using "fixtures/cdh/`design'.csv", clear varnames(1) asdouble
                if `deletion'>0 drop if state==`deletion'
                local covopt
                if `adjusted' local covopt controls(x1 x2)
                quietly did_multiplegt_dyn y state time treatment, effects(`effects') `covopt' graph_off _no_updates
                post `out' ("`design'") (`adjusted') (`effects') (`deletion') (e(Av_tot_effect)) (e(se_avg_total_effect))
            }
            display "Completed `design', adjusted=`adjusted', effects=`effects'"
        }
    }
}
postclose `out'
use "cdh_generated.dta", clear
export delimited using "cdh_generated.csv", replace
