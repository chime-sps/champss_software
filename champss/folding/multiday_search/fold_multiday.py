import datetime as dt
from glob import glob
import time

import click
import folding.fold_candidate as fold_candidate
import numpy as np
from beamformer.strategist.strategist import PointingStrategist
from beamformer.utilities.common import get_data_list
from scheduler.workflow import schedule_workflow_job
from sps_databases import db_api, db_utils
from sps_pipeline.pipeline import default_datpath


def find_all_dates_with_data(ra, dec, basepath, nday=0, start_date=""):
    filepaths = np.sort(glob(f"{basepath}/*/*/*"))
    pst = PointingStrategist(create_db=False)

    dates_with_data = []

    for filepath in filepaths:
        if "log" in filepath:
            continue
        year = int(filepath.split("/")[-3])
        month = int(filepath.split("/")[-2])
        day = int(filepath.split("/")[-1])

        date = dt.datetime(year, month, day)

        if start_date:
            if date < start_date:
                continue

        active_pointing = pst.get_single_pointing(ra, dec, date)

        files = get_data_list(
            active_pointing[0].max_beams, basepath=basepath, extn="dat"
        )
        if len(files) > 0:
            print(filepath, len(files))
            dates_with_data.append(date.strftime("%Y%m%d"))

        if nday:
            if len(dates_with_data) >= nday:
                return dates_with_data

    return dates_with_data


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--fs_id",
    type=str,
    default="",
    help="FollowUpSource ID, to fold from database values",
)
@click.option(
    "--db-port",
    default=27017,
    type=int,
    help="Port used for the mongodb database.",
)
@click.option(
    "--db-host",
    default="sps-archiver1",
    type=str,
    help="Host used for the mongodb database.",
)
@click.option(
    "--db-name",
    default="sps",
    type=str,
    help="Name used for the mongodb database.",
)
@click.option(
    "--foldpath",
    default="/data/chime/sps/archives",
    type=str,
    help="Path for created files during fold step.",
)
@click.option(
    "--datpath",
    default=default_datpath,
    type=str,
    help="Path to the raw data folder.",
)
@click.option(
    "--nday",
    default=0,
    type=int,
    help="Number of days to fold. Default is to fold all available days.",
)
@click.option(
    "--start-date",
    type=click.DateTime(["%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"]),
    required=False,
    help="Start date of data to process. Default = Today in UTC",
)
@click.option(
    "--overwrite-folding",
    is_flag=True,
    help="Re-run folding even if already folded on this date.",
)
@click.option(
    "--use-workflow",
    is_flag=True,
    help="Queue folding jobs in parallel into Workflow, otherwise run locally.",
)
@click.option(
    "--workflow-buckets-name",
    default="champss-processing",
    type=str,
    help="Which Worklow DB to create/use.",
)
@click.option(
    "--docker-image-name",
    default="sps-archiver1.chime:5000/champss_software:latest",
    type=str,
    help="Which Docker Image name to use.",
)
@click.option(
    "--docker-service-name-prefix",
    default="fold-multiday",
    type=str,
    help="What prefix to apply to the Docker Service name",
)
@click.option(
    "--binary-vmax",
    default=None,
    type=float,
    help=(
        "Maximum orbital velocity in km/s for a velocity-based F0 search range after "
        "folding (binary candidates). Default: +-2 phase wraps."
    ),
)
@click.option(
    "--f0-centre-offset",
    default=0.0,
    type=float,
    help="Centre of the F0 search grid relative to the folding frequency (Hz); with --binary-vmax.",
)
def main(
    fs_id,
    db_port,
    db_host,
    db_name,
    foldpath,
    datpath,
    nday,
    start_date,
    overwrite_folding,
    use_workflow,
    workflow_buckets_name,
    docker_image_name,
    docker_service_name_prefix,
    binary_vmax,
    f0_centre_offset,
):
    db = db_utils.connect(host=db_host, port=db_port, name=db_name)
    source = db_api.get_followup_source(fs_id)
    if source.folding_history:
        fold_dates = [
            entry["date"].strftime("%Y%m%d") for entry in source.folding_history
        ]
    else:
        fold_dates = []
    ra = source.ra
    dec = source.dec
    dm = source.dm
    nchan_tier = int(np.ceil(np.log2(dm // 212.5 + 1)))
    nchan = 1024 * (2**nchan_tier)
    dates_with_data = find_all_dates_with_data(
        ra, dec, datpath, nday=nday, start_date=start_date
    )
    print(f"Folding {len(dates_with_data)} days of data: {dates_with_data}")
    for i, date in enumerate(dates_with_data):
        if date in fold_dates:
            print(f"Already folded on {date}, skipping...")
            continue

        if use_workflow:
            docker_name = f"{docker_service_name_prefix}-{date}-{fs_id}"
            docker_memory_reservation = (nchan / 1024) * 8
            docker_mounts = [
                f"{datpath}:{datpath}",
                f"{foldpath}:{foldpath}",
            ]

            workflow_function = "folding.fold_candidate.main"
            workflow_params = {
                "date": date,
                "fs_id": fs_id,
                "db_host": db_host,
                "db_port": db_port,
                "db_name": db_name,
                "write_to_db": True,
                "using_workflow": True,
                "foldpath": foldpath,
                "datpath": datpath,
                "overwrite_folding": overwrite_folding,
                "binary_vmax": binary_vmax,
                "f0_centre_offset": f0_centre_offset,
            }
            workflow_tags = [
                "fold",
                "multiday",
                date,
                fs_id,
            ]

            schedule_workflow_job(
                docker_image_name,
                docker_mounts,
                docker_name,
                docker_memory_reservation,
                workflow_buckets_name,
                workflow_function,
                workflow_params,
                workflow_tags,
                cleanup=True,
                # previous no cleanup used since wait_for_no_tasks_in_states will cleanup and properly create logs
                # but that cleanup only starts if every job has been scheduled
            )
            if i == 0:
                # Wait longer after first job so it creates the parfile
                # before subsequent jobs start, avoiding PEPOCH race condition
                print("Waiting for first folding job to create parfile...")
                time.sleep(5)
            else:
                time.sleep(1)
        else:
            args = [
                "--date",
                str(date),
                "--fs_id",
                str(fs_id),
                "--foldpath",
                str(foldpath),
                "--datpath",
                str(datpath),
                "--db-port",
                str(db_port),
                "--db-name",
                str(db_name),
                "--db-host",
                str(db_host),
                "--write-to-db",
            ]
            if overwrite_folding:
                args.append("--overwrite-folding")
            if binary_vmax:
                args += [
                    "--binary-vmax",
                    str(binary_vmax),
                    "--f0-centre-offset",
                    str(f0_centre_offset),
                ]
            fold_candidate.main(
                args=args,
                standalone_mode=False,
            )


if __name__ == "__main__":
    main()
