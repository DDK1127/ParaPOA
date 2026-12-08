# POSIX awk. All ratios use medians; global baseline is none at k=1.
BEGIN {FS=OFS=","}
FNR==NR {
    if (FNR>1) {a=$1 SUBSEP $2; identity[a]=$5; delta[a]=$6; same[a]=$8; duplicates[a]=$12}
    next
}
FNR==1 {next}
{
    key=$1 SUBSEP $2 SUBSEP $3
    if (!(key in count)) {
        keys[++groups]=key; dataset[key]=$1; k[key]=$2; variant[key]=$3
        prefix[key]=$6; score[key]=$7; scheduler[key]=$8
    }
    n=++count[key]
    for (c=9;c<=24;++c) values[key,c,n]=$c+0
}
function median(key,c,    a,n,i,j,x) {
    n=count[key]
    for (i=1;i<=n;++i) a[i]=values[key,c,i]
    for (i=2;i<=n;++i) {x=a[i];j=i-1;while(j>=1 && a[j]>x){a[j+1]=a[j];--j};a[j+1]=x}
    return n%2 ? a[(n+1)/2] : (a[n/2]+a[n/2+1])/2
}
function extreme(key,c,high,    x,i,v) {
    x=values[key,c,1]
    for(i=2;i<=count[key];++i){v=values[key,c,i];if((high && v>x)||(!high && v<x))x=v}
    return x
}
function ratio(a,b) {
    if(b<=0){print "Timing below reporting resolution or missing baseline" > "/dev/stderr";exit 1}
    return a/b
}
END {
    summary=out "/summary.csv"; effects=out "/effects.csv"; snapshots=out "/snapshot-effects.csv"
    leave=out "/leave-one-out.csv"; primary=out "/primary16.csv"
    print "dataset,k,variant,prefix_scan,score_mode,scheduler,repeats,total_median_s,total_min_s,total_max_s,kernel_median_s,kernel_min_s,kernel_max_s,global_total_speedup,global_kernel_speedup,within_k_total_speedup,within_k_kernel_speedup,snapshot_total_speedup,snapshot_kernel_speedup,peak_dp_bytes_median,batches_median,queued_tasks_median,queue_batches_median,max_workers_max,int16_tasks_median,int32_tasks_median,pack_median_s,h2d_median_s,d2h_median_s,unpack_median_s,fuse_median_s,toposort_median_s,consensus_median_s,truth_identity,truth_delta_pp,same_k1_pct,duplicate_nodes_pct" > summary
    print "dataset,k,factor,without,with,total_speedup,kernel_speedup,dp_bytes_ratio,without_total_min_s,without_total_max_s,with_total_min_s,with_total_max_s" > effects
    print "dataset,variant,k,snapshot_total_speedup,snapshot_kernel_speedup,truth_identity,truth_delta_pp,same_k1_pct,without_total_min_s,without_total_max_s,with_total_min_s,with_total_max_s" > snapshots
    print "dataset,k,removed_factor,without_k,without_variant,without_total_s,full_total_s,total_speedup,kernel_speedup,without_total_min_s,without_total_max_s,full_total_min_s,full_total_max_s" > leave
    print "dataset,S,P,I,Q,k,variant,total_median_s,kernel_median_s,global_total_speedup,global_kernel_speedup,truth_identity,truth_delta_pp,same_k1_pct" > primary
    for(g=1;g<=groups;++g){key=keys[g];for(c=9;c<=24;++c)med[key,c]=median(key,c)}
    for(g=1;g<=groups;++g){
        key=keys[g];d=dataset[key];level=k[key];v=variant[key];stem=d SUBSEP
        global=stem 1 SUBSEP "none"; localbase=stem level SUBSEP "none"; sbase=stem 1 SUBSEP v
        acc=d SUBSEP level
        printf "%s,%d,%s,%d,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s,%s,%s,%s\n",
            d,level,v,prefix[key],score[key],scheduler[key],count[key],med[key,9],extreme(key,9,0),extreme(key,9,1),
            med[key,10],extreme(key,10,0),extreme(key,10,1),ratio(med[global,9],med[key,9]),ratio(med[global,10],med[key,10]),
            ratio(med[localbase,9],med[key,9]),ratio(med[localbase,10],med[key,10]),ratio(med[sbase,9],med[key,9]),ratio(med[sbase,10],med[key,10]),
            med[key,18],med[key,19],med[key,20],med[key,21],extreme(key,22,1),med[key,23],med[key,24],
            med[key,11],med[key,12],med[key,13],med[key,14],med[key,15],med[key,16],med[key,17],identity[acc],delta[acc],same[acc],duplicates[acc] > summary
        if(level>1)
            printf "%s,%s,%d,%.6f,%.6f,%s,%s,%s,%.3f,%.3f,%.3f,%.3f\n",d,v,level,
                ratio(med[sbase,9],med[key,9]),ratio(med[sbase,10],med[key,10]),identity[acc],delta[acc],same[acc],
                extreme(sbase,9,0),extreme(sbase,9,1),extreme(key,9,0),extreme(key,9,1) > snapshots
        if((level==1 || level==8) && v!="PIQ-auto")
            printf "%s,%d,%d,%d,%d,%d,%s,%.3f,%.3f,%.6f,%.6f,%s,%s,%s\n",d,level==8,prefix[key],score[key]=="auto",scheduler[key]=="queue",level,v,
                med[key,9],med[key,10],ratio(med[global,9],med[key,9]),ratio(med[global,10],med[key,10]),identity[acc],delta[acc],same[acc] > primary
    }
    split("P P P P I I I I Q Q Q Q",factor," ")
    split("none I Q IQ none P Q PQ none P I PI",before," ")
    split("P PI PQ PIQ I PI IQ PIQ Q PQ IQ PIQ",after," ")
    for(g=1;g<=groups;++g){
        key=keys[g];if(variant[key]!="none")continue
        d=dataset[key];level=k[key];stem=d SUBSEP level SUBSEP
        for(i=1;i<=12;++i){a=stem before[i];b=stem after[i]
            printf "%s,%d,%s,%s,%s,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f\n",d,level,factor[i],before[i],after[i],
                ratio(med[a,9],med[b,9]),ratio(med[a,10],med[b,10]),ratio(med[a,18],med[b,18]),extreme(a,9,0),extreme(a,9,1),extreme(b,9,0),extreme(b,9,1) > effects
        }
        if(level>1){
            full=stem "PIQ"
            for(i=1;i<=4;++i){
                if(i==1){removed="S";wk=1;wv="PIQ"}else{wk=level;removed=(i==2?"P":(i==3?"I":"Q"));wv=(i==2?"IQ":(i==3?"PQ":"PI"))}
                a=d SUBSEP wk SUBSEP wv
                printf "%s,%d,%s,%d,%s,%.3f,%.3f,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f\n",d,level,removed,wk,wv,med[a,9],med[full,9],
                    ratio(med[a,9],med[full,9]),ratio(med[a,10],med[full,10]),extreme(a,9,0),extreme(a,9,1),extreme(full,9,0),extreme(full,9,1) > leave
            }
        }
    }
}
