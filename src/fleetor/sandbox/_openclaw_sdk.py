"""Original OpenClaw gateway adapter; imported only when the backend starts."""

from pssdk import BaseSandboxClusterTool, with_retry

@with_retry(max_attempts=3, retry_interval=10, infinite_retry_on_resource_limit=True, exclude_methods=[])
class _OpenClawSandboxClusterTool(BaseSandboxClusterTool):

    def run_async(self, task_id, agent='openclaw', temperature=0.0,
                  max_retries=1, max_episodes=100, parser_name='json',
                  top_p=1, top_k=1, disable_volume='true',
                  task_bundle=None, model=None, server_ip=None,
                  proxy=None, max_new_tokens=None, stop_word=None,
                  extra_args=None, mac_api=None, api_url=None,
                  stream=False, enable_thinking=False, call_timeout=0):
        body = dict(
            agent=agent, task_bundle=task_bundle, max_retries=max_retries,
            parser_name=parser_name, extra_args=extra_args, mac_api=mac_api,
            task_id=task_id, stop_word=stop_word, max_episodes=max_episodes,
            top_p=top_p, proxy=proxy, disable_volume=disable_volume,
            max_new_tokens=max_new_tokens, top_k=top_k, server_ip=server_ip,
            temperature=temperature, model=model, api_url=api_url,
            stream=stream, enable_thinking=enable_thinking,
        )
        return self._gateway_post(uri="/run_async", request_body=body,
                                  call_timeout=call_timeout, params={}, headers={})

    def get_status(self, job_id, call_timeout=0):
        return self._gateway_post(uri="/get_status",
                                  request_body={"job_id": job_id},
                                  call_timeout=call_timeout, params={}, headers={})

    def get_running_log(self, job_id, call_timeout=0):
        return self._gateway_post(uri="/get_running_log",
                                  request_body={"job_id": job_id},
                                  call_timeout=call_timeout, params={}, headers={})

