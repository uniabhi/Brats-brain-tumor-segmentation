# Five-minute AWS demo

Use the [CloudFormation template](../infra/aws/neuroseg-preview.yaml) for a private
ONNX demo in `us-east-1`. It creates one `t3.medium` instance with an encrypted
20 GiB gp3 root disk, standard CPU credits, and a security group with zero
inbound rules. Browser and file transfer traffic use Session Manager.
The instance’s public IPv4 address is for outbound HTTPS.

The five-minute countdown starts after the app is ready and you explicitly
start it. A separate timer powers off the instance 30 minutes after boot
if setup stalls. EC2 terminates the instance and deletes its root disk on
poweroff. Download any outputs you want before the countdown ends.
There is no model bucket, registry mirror, NAT gateway, or load balancer.
[EC2 shutdown behavior](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Using_ChangingInstanceInitiatedShutdownBehavior.html)

Five minutes costs about **US$0.004 for EC2 and IPv4** at current rates.
Thirty minutes costs roughly **US$0.03** including the allocated root disk,
before any data transfer or tax. AWS bills the instance during setup as well.
[EC2 pricing](https://aws.amazon.com/ec2/instance-types/t3/) ·
[IPv4 pricing](https://aws.amazon.com/vpc/pricing/) ·
[gp3 pricing](https://aws.amazon.com/ebs/general-purpose/)

## Prepare before launching

Refresh your AWS CLI sign-in and install the
[Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html).
Your AWS identity needs stack creation and Session Manager permissions for
both SSH and port forwarding. Have a GHCR classic token with `read:packages`
ready for the private image. Generate a fresh SSH key under the ignored
`outputs/` directory. Only its public half goes to CloudFormation.

```powershell
$region = 'us-east-1'
$stack = 'neuroseg-preview'
$workDir = (New-Item -ItemType Directory -Force .\outputs\aws-preview).FullName
$keyFile = Join-Path $workDir 'preview-key'
if (Test-Path $keyFile) { throw 'Use a new key filename or reuse your existing key deliberately' }
ssh-keygen -t ed25519 -f $keyFile -C neuroseg-preview
$previewPublicKey = (Get-Content "$keyFile.pub" -Raw).Trim()

aws sts get-caller-identity --region $region
aws cloudformation validate-template --template-body file://infra/aws/neuroseg-preview.yaml --region $region
aws cloudformation deploy --template-file infra/aws/neuroseg-preview.yaml --stack-name $stack --capabilities CAPABILITY_IAM --parameter-overrides "PreviewPublicKey=$previewPublicKey" --no-execute-changeset --region $region
```

Execute the reviewed change set in CloudFormation when ready to set up the
demo. Wait for the stack and the instance to appear in Systems Manager.
In a Session Manager shell, run `sudo systemctl is-active docker` and check
`systemctl list-timers neuroseg-backstop.timer`.

## Bring one approved model export

For this demo, the **Attention U-Net / FLAIR + T1ce** export is sufficient.
Transfer it directly over SSH through Session Manager if it is approved for
the AWS host. Use synthetic MRI inputs from the workstation when presenting
the demo. [AWS instructions for SSH over Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-getting-started-enable-ssh-connections.html)

```powershell
$instanceId = aws cloudformation describe-stacks --stack-name $stack --region $region --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue | [0]" --output text
$sshConfig = Join-Path $workDir 'ssh.config'
@"
Host neuroseg-preview
    HostName $instanceId
    User ec2-user
    IdentityFile "$($keyFile.Replace('\', '/'))"
    IdentitiesOnly yes
    UserKnownHostsFile "$($workDir.Replace('\', '/'))/known_hosts"
    ProxyCommand C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe "aws ssm start-session --target %h --document-name AWS-StartSSHSession --parameters portNumber=%p --region $region"
"@ | Set-Content -Encoding ascii -LiteralPath $sshConfig
$modelFile = 'outputs/verification/phase3_onnx_run2/attunet_flair_t1ce.onnx'
scp -F $sshConfig $modelFile 'neuroseg-preview:/home/ec2-user/attunet_flair_t1ce.onnx'
ssh -F $sshConfig neuroseg-preview
```

In the EC2 shell, run `sudo -i` and then run the following. The registry
token is entered at a silent prompt. Docker uses a temporary login
configuration and removes the credential after the pull.

```bash
set -euo pipefail
model_dir=/var/lib/neuroseg/models
install -d -m 0750 -o root -g 10001 "$model_dir"
install -m 0640 -o root -g 10001 /home/ec2-user/attunet_flair_t1ce.onnx "$model_dir/attunet_flair_t1ce.onnx"

image='ghcr.io/uniabhi/brats-brain-tumor-segmentation@sha256:39c8d2627a0394b63dc346d128acf1f8614508d76d9ab760d84b033dbf06b889'
docker_config="$(mktemp -d)"
trap 'rm -f "$docker_config/config.json"; rmdir "$docker_config"' EXIT
read -r -p 'GHCR username: ' ghcr_user
read -rs -p 'GHCR read token: ' ghcr_token
printf '\n'
printf '%s' "$ghcr_token" | docker --config "$docker_config" login ghcr.io --username "$ghcr_user" --password-stdin
unset ghcr_token
docker --config "$docker_config" pull "$image"
docker --config "$docker_config" logout ghcr.io

docker run --detach --name neuroseg --pull never --publish 127.0.0.1:8765:8765 \
  --mount "type=bind,source=$model_dir,target=/opt/neuroseg/outputs/onnx,readonly" "$image"
curl --fail --silent --show-error --retry 10 --retry-all-errors --retry-delay 1 http://127.0.0.1:8765/health
curl --fail --silent --show-error http://127.0.0.1:8765/models
```

## Start the five-minute demo

In another PowerShell terminal with the same region and instance ID, open
the browser tunnel. Keep this terminal running during the demo.

```powershell
aws ssm start-session --target $instanceId --document-name AWS-StartPortForwardingSession --parameters "portNumber=8765,localPortNumber=18765" --region $region
```

Open [http://127.0.0.1:18765](http://127.0.0.1:18765) and select **Your MRI**,
**Attention U-Net**, and **FLAIR + T1ce**. Use the
[synthetic MRI walkthrough](DOCKER.md#reproduce-the-readme-demo) to confirm
prediction and mask download. Check that the backstop has at least five
minutes left. When ready to present, run this in the EC2 shell:

```bash
sudo systemd-run --on-active=5min --timer-property=AccuracySec=1s --unit=neuroseg-demo-end /usr/bin/systemctl poweroff
systemctl list-timers 'neuroseg-*'
```

After the demo, confirm EC2 shows the instance as terminated, then remove the
stack so the network, temporary public key, and IAM resources are cleaned up.
You can also delete the stack to end the session early.

```powershell
aws cloudformation delete-stack --stack-name $stack --region $region
aws cloudformation wait stack-delete-complete --stack-name $stack --region $region
```
