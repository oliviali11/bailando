from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import subprocess
import os
from pathlib import Path
from typing import List
import uuid
import asyncio
import re
import logging
from models import MusicRequest, TaskStatus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path("./workspace")
EDGE_REPO = "https://github.com/Stanford-TML/EDGE.git"
EDGE_DIR = BASE_DIR / "EDGE"

# Store task statuses
# TODO: use Redis
task_store = {}

def setup_directories():
    """Initialize required directories"""
    BASE_DIR.mkdir(exist_ok=True)
    
def run_command(cmd: str, cwd: Path = None) -> subprocess.CompletedProcess:
    """Execute shell command with error handling"""
    env = os.environ.copy()
    # Add Anaconda and Homebrew to PATH
    env['PATH'] = f"/Users/oliviali/anaconda3/bin:/opt/homebrew/bin:{env.get('PATH', '')}"

    env['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            env=env,
            check=True,
            capture_output=True,
            text=True
        )
        return result
    except subprocess.CalledProcessError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Command failed: {e.stderr}"
        )

def clone_edge_repo():
    """Clone EDGE repository if not exists"""
    if not EDGE_DIR.exists():
        logger.info("Cloning EDGE repository...")
        run_command(f"git clone {EDGE_REPO}", cwd=BASE_DIR)
    else:
        # Check if it actually has files
        test_file = EDGE_DIR / "test.py"
        if not test_file.exists():
            logger.warning("EDGE directory exists but is empty! Re-cloning...")
            import shutil
            shutil.rmtree(EDGE_DIR)
            run_command(f"git clone {EDGE_REPO}", cwd=BASE_DIR)
        else:
            logger.info("EDGE repository already exists")

def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from URL"""
    patterns = [
        r'(?:v=|\/)([0-9A-Za-z_-]{11}).*',
        r'(?:embed\/)([0-9A-Za-z_-]{11})',
        r'(?:watch\?v=)([0-9A-Za-z_-]{11})'
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

async def process_music_generation(task_id: str, urls: List[str]):
    """Background task to process music and generate motions"""
    try:
        logger.info(f"Starting task {task_id}")
        task_store[task_id]["status"] = "processing"
        task_store[task_id]["video_files"] = {
            "motion_files": [],
            "fbx_files": [],
            "video_files": []
        }
        
        # Setup directories
        output_folder = EDGE_DIR / "custom_music"
        motion_folder = EDGE_DIR / "SMPL-to-FBX" / "motions"
        render_folder = EDGE_DIR / "renders"
        
        output_folder.mkdir(parents=True, exist_ok=True)
        motion_folder.mkdir(parents=True, exist_ok=True)
        render_folder.mkdir(parents=True, exist_ok=True)
        
        logger.info("Checking EDGE repo...")
        clone_edge_repo()
        
        # Download music from URLs
        task_store[task_id]["message"] = "Downloading music..."
        logger.info("Starting downloads...")
        
        video_ids = []
        for url in urls:
            logger.info(f"Downloading: {url}")
            video_id = extract_video_id(url)
            if video_id:
                video_ids.append(video_id)
                logger.info(f"Extracted video ID: {video_id}")
            
            cmd = f'/Users/oliviali/anaconda3/bin/yt-dlp -x --audio-format wav --audio-quality 0 \
                --remote-components ejs:github \
                --ffmpeg-location /opt/homebrew/bin \
                -o "{output_folder}/%(id)s.%(ext)s" "{url}"'
            
            logger.info(f"Running download command...")
            await asyncio.get_event_loop().run_in_executor(
                None, run_command, cmd, EDGE_DIR
            )
            logger.info("Download complete")
        
        # Generate motions
        task_store[task_id]["message"] = "Generating motions..."
        logger.info("Generating motions...")
        cmd = f'/Users/oliviali/anaconda3/envs/edge/bin/python test.py \
            --music_dir "{output_folder}/" --save_motions --motion_save_dir "{motion_folder}"'
        
        await asyncio.get_event_loop().run_in_executor(
            None, run_command, cmd, EDGE_DIR
        )
        
        logger.info("Motion generation complete! Finding files...")
        
        # Find files created for this task
        task_files = {
            "motion_files": [],
            "fbx_files": [],
            "video_files": []
        }
        
        # Look for files matching the video IDs
        for video_id in video_ids:
            logger.info(f"Looking for files with video ID: {video_id}")
            
            # Find video files
            if render_folder.exists():
                for mp4 in render_folder.glob("*.mp4"):
                    if video_id in mp4.name:
                        task_files["video_files"].append(f"renders/{mp4.name}")
                        logger.info(f"Found video file: {mp4.name}")
        
        # If no files found with video ID, just grab the most recent ones
        if not task_files["video_files"] and render_folder.exists():
            logger.warning("No files found with video ID, using most recent files")
            all_videos = sorted(render_folder.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)
            if all_videos:
                # Just take the most recent video
                task_files["video_files"].append(f"renders/{all_videos[0].name}")
                logger.info(f"Using most recent video: {all_videos[0].name}")
        
        task_store[task_id]["files"] = task_files

        import shutil
        shutil.rmtree(BASE_DIR / "EDGE/workspace/EDGE/custom_music")
        
        logger.info(f"Task completed! Files: {task_files}")
        task_store[task_id]["status"] = "completed"
        task_store[task_id]["message"] = "Processing complete!"
        
    except Exception as e:
        logger.error(f"Task failed: {e}", exc_info=True)
        task_store[task_id]["status"] = "failed"
        task_store[task_id]["message"] = str(e)

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    setup_directories()
    logger.info("FastAPI backend started!")

@app.post("/generate-motion", response_model=TaskStatus)
async def generate_motion(
    request: MusicRequest,
    background_tasks: BackgroundTasks
):
    """
    Start music-to-motion generation process
    
    - urls: List of YouTube URLs to process
    """
    logger.info("Endpoint called!")
    logger.info(f"Request: {request}")
    
    task_id = str(uuid.uuid4())
    logger.info(f"Created task_id: {task_id}")
    
    task_store[task_id] = {
        "status": "queued",
        "message": "Task queued",
        "files": {}
    }
    
    # Convert HttpUrl objects to strings
    url_strings = [str(url) for url in request.urls]
    logger.info(f"URL strings: {url_strings}")
    
    # Add to background tasks
    logger.info("Adding background task...")
    background_tasks.add_task(process_music_generation, task_id, url_strings)
    logger.info("Background task added!")
    
    return TaskStatus(
        task_id=task_id,
        status="queued",
        message="Task started"
    )

@app.get("/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str):
    """Check the status of a task"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return TaskStatus(
        task_id=task_id,
        **{k: v for k, v in task_store[task_id].items() if k != "files"}
    )

@app.get("/results/{task_id}")
async def get_results(task_id: str):
    """Get the results/files from a completed task"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    
    if task_store[task_id]["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Task not completed. Status: {task_store[task_id]['status']}"
        )
    
    # Return only files for this task
    files = task_store[task_id].get("files", {
        "motion_files": [],
        "fbx_files": [],
        "video_files": []
    })
    
    return {
        "task_id": task_id,
        **files
    }

@app.get("/download/{task_id}/{filepath:path}")
async def download_file(task_id: str, filepath: str):
    """Serve a file from the EDGE workspace"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    
    # Security: only allow files in the task's file list
    task_files = task_store[task_id].get("files", {})
    all_files = (
        task_files.get("motion_files", []) +
        task_files.get("fbx_files", []) +
        task_files.get("video_files", [])
    )
    
    # Check if filepath is in allowed files
    filepath_matches = False
    for allowed_file in all_files:
        if filepath in allowed_file or allowed_file in filepath:
            filepath_matches = True
            break
    
    if not filepath_matches:
        raise HTTPException(status_code=403, detail="File not accessible")
    
    # Construct full file path
    if filepath.startswith("renders/"):
        file_path = EDGE_DIR / filepath
    elif filepath.startswith("SMPL-to-FBX/"):
        file_path = EDGE_DIR / filepath
    else:
        # Try to find it in common locations
        file_path = None
        for search_path in [
            EDGE_DIR / "renders" / filepath,
            EDGE_DIR / "SMPL-to-FBX" / "motions" / filepath,
            EDGE_DIR / "SMPL-to-FBX" / "fbx_out" / filepath
        ]:
            if search_path.exists():
                file_path = search_path
                break
    
    if not file_path or not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    # Determine media type
    if filepath.endswith(".mp4"):
        media_type = "video/mp4"
    elif filepath.endswith(".pkl"):
        media_type = "application/octet-stream"
    elif filepath.endswith(".fbx"):
        media_type = "application/octet-stream"
    else:
        media_type = "application/octet-stream"
    
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=file_path.name
    )

@app.delete("/cleanup")
async def cleanup():
    """Clean up workspace (use with caution)"""
    import shutil
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    setup_directories()
    task_store.clear()
    return {"message": "Workspace cleaned"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8888)