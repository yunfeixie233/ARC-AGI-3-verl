#!/bin/bash

# Usage: ./set_git_tokens.sh /path/to/root/directory

# Check if root directory is provided
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <root_directory>"
    echo "Example: $0 ~/projects"
    exit 1
fi

ROOT_DIR="$1"
GITHUB_TOKEN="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"
GITHUB_USERNAME="yunfeixie233"
GIT_EMAIL="x908717327@gmail.com"

echo "Searching for Git repositories in immediate subdirectories under $ROOT_DIR..."

# Find .git directories only in immediate subdirectories (depth=1)
find "$ROOT_DIR" -maxdepth 2 -name ".git" -type d | while read -r git_dir; do
    # Get the repository directory (parent of .git)
    repo_dir="$(dirname "$git_dir")"
    
    echo "Configuring Git repository: $repo_dir"
    
    # Change to the repository directory
    cd "$repo_dir" || continue
    
    # Set repository-specific Git configurations
    git config user.name "yunfeixie"
    git config user.email "$GIT_EMAIL"
    
    # Configure credential helper for this repository
    git config credential.helper store
    
    # Store the credentials for github.com for this repository
    git config credential.https://github.com.username "$GITHUB_USERNAME"
    
    # Create a temporary file to update credentials
    echo "https://$GITHUB_USERNAME:$GITHUB_TOKEN@github.com" > ~/.git-credentials-temp
    
    # Use the git credential store to save these credentials
    git credential approve < ~/.git-credentials-temp
    
    # Remove temporary file
    rm ~/.git-credentials-temp
    
    echo "✓ Configured token for $repo_dir"
done

echo "Done! All Git repositories in immediate subdirectories have been configured with the provided token."