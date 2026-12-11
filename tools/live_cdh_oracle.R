# Standalone official R oracle, shared by language-specific comparison workflows.
# Usage: Rscript tools/live_cdh_oracle.R fixture_directory output.csv [official_R_source]
args <- commandArgs(TRUE)
stopifnot(length(args)>=2L)
fixture <- normalizePath(args[1],winslash="/",mustWork=TRUE)
output <- args[2]
options(DID_USE_RCPP=FALSE)
suppressPackageStartupMessages(library(polars))
if(length(args)>=3L) {
  # Local fallback when no compiler is available: source unmodified upstream R
  # functions and use upstream's explicit non-Rcpp calculation path.
  for(pkg in c("MASS","car","fixest","dplyr","data.table","ggplot2","lmtest","sandwich","cowplot","rnames","haven","openxlsx"))
    suppressPackageStartupMessages(library(pkg,character.only=TRUE))
  upstream_env <- new.env(parent=globalenv())
  for(file in list.files(file.path(args[3],"R"),pattern="[.]R$",full.names=TRUE)) sys.source(file,envir=upstream_env)
  official <- upstream_env$did_multiplegt_dyn
  engine <- "official unmodified R source; DID_USE_RCPP=FALSE"
} else {
  stopifnot(requireNamespace("DIDmultiplegtDYN",quietly=TRUE))
  official <- DIDmultiplegtDYN::did_multiplegt_dyn
  engine <- paste("DIDmultiplegtDYN",as.character(packageVersion("DIDmultiplegtDYN")))
}
rows <- list()
for(design in c("common","staggered","single_cohorts")) for(adjusted in 0:1) for(effects in 1:3) {
  original <- read.csv(file.path(fixture,paste0(design,".csv")))
  original$D <- as.integer(original$g>0 & original$time>=original$g)
  for(deletion in c(0,sort(unique(original$state)))) {
    d <- if(deletion==0)original else original[original$state!=deletion,]
    result <- tryCatch({
      capture.output(value <- official(d,outcome="y",group="state",time="time",treatment="D",
        effects=effects,controls=if(adjusted)c("x1","x2")else NULL,graph_off=TRUE))
      data.frame(design,adjusted,effects,deletion,estimate=value$results$ATE[1,"Estimate"],
        native_se=value$results$ATE[1,"SE"],status="PASS",reason="",engine)
    },error=function(e) data.frame(design,adjusted,effects,deletion,estimate=NA_real_,native_se=NA_real_,
      status="UPSTREAM_ERROR",reason=conditionMessage(e),engine))
    rows[[length(rows)+1L]] <- result
    # Retain partial evidence if a later official invocation fails.
    write.csv(do.call(rbind,rows),output,row.names=FALSE,na="")
  }
}
result <- do.call(rbind,rows)
stopifnot(nrow(result)==162L,all(result$status=="PASS"))
cat("Generated 162 current official CDH R full/deletion comparisons\n")
