#!/bin/bash

# ======== To run the script execute:
# > chmod +x setup.sh
# > ./setup.sh <USER> (in this case `robot`)

echo "Running startup tasks..."

sudo usermod -aG audio "$1"

sudo chown $1:video /dev/video*

sudo chown -R $1:1000 data/

# chown robot:video /dev/video*


# TARGET_DIR="/dev/video*"

# if chown robot:robot "$TARGET_DIR" 2>/dev/null; then
#   echo "Ownership of $TARGET_DIR changed to robot."
# else
#   echo "⚠️ Could not change ownership of $TARGET_DIR (likely due to permission issues)."
# fi

# exec /bin/bash

echo "Done!"