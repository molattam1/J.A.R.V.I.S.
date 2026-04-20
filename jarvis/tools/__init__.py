"""
Tools — Python functions for JARVIS capabilities.
Native Python for internal; MCP for external.
"""

import subprocess
import os
import asyncio
from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import httpx
from datetime import datetime


async def shell(command: str) -> str:
    """Execute a shell command and return output."""
    try:
        result = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=os.getcwd()
        )
        stdout, stderr = await result.communicate()
        
        output = stdout.decode().strip()
        error = stderr.decode().strip()
        
        if result.returncode != 0:
            return f"Command failed (exit code {result.returncode}):\n{error}"
        return output
    except Exception as e:
        return f"Shell execution error: {str(e)}"


async def note(content: str, filename: Optional[str] = None) -> str:
    """Save a note to a file."""
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"note_{timestamp}.md"
    
    notes_dir = Path(__file__).parent.parent.parent / "data" / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = notes_dir / filename
    filepath.write_text(content)
    
    return f"Note saved to {filepath}"


async def stats() -> str:
    """Get system stats."""
    try:
        # CPU usage
        cpu_result = await asyncio.create_subprocess_shell(
            "top -bn1 | grep 'Cpu(s)' | sed 's/.*, *\\([0-9.]*\\)%* id.*/\\1/' | awk '{print 100 - $1}'",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        cpu_stdout, _ = await cpu_result.communicate()
        cpu_usage = cpu_stdout.decode().strip()
        
        # Memory usage
        mem_result = await asyncio.create_subprocess_shell(
            "free | grep Mem | awk '{printf \"%.2f\", $3/$2 * 100.0}'",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        mem_stdout, _ = await mem_result.communicate()
        mem_usage = mem_stdout.decode().strip()
        
        # Disk usage
        disk_result = await asyncio.create_subprocess_shell(
            "df / | tail -1 | awk '{print $5}'",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        disk_stdout, _ = await disk_result.communicate()
        disk_usage = disk_stdout.decode().strip()
        
        return f"""System Stats:
CPU Usage: {cpu_usage}%
Memory Usage: {mem_usage}%
Disk Usage: {disk_usage}%"""
    except Exception as e:
        return f"Stats error: {str(e)}"


async def web(url: str) -> str:
    """Fetch content from a web URL."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            
            # Truncate if too long
            content = response.text
            if len(content) > 10000:
                content = content[:10000] + "\n\n[Content truncated...]"
            
            return content
    except Exception as e:
        return f"Web fetch error: {str(e)}"


# Recall functions will be implemented with memory system
async def recall(query: str) -> str:
    """Recall information from memory (placeholder)."""
    return "Recall functionality not yet implemented"


async def session_recall(query: str) -> str:
    """Recall from current session (placeholder)."""
    return "Session recall functionality not yet implemented"


# Tool registry
TOOLS = {
    "shell": shell,
    "note": note,
    "stats": stats,
    "web": web,
    "recall": recall,
    "session_recall": session_recall,
}


async def execute_tool(tool_name: str, **kwargs) -> str:
    """Execute a tool by name with given arguments."""
    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}"
    
    try:
        result = await TOOLS[tool_name](**kwargs)
        return result
    except Exception as e:
        return f"Tool execution error: {str(e)}"
