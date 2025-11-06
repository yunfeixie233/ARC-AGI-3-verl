"""
Simple synchronization test without Ray.
Directly initializes 8 ARCEnv instances and tests synchronization.
"""

import os
import time
import logging
import numpy as np
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ['ARC_API_KEY'] = '4a4a4a5b-639d-4765-aa63-11f6803d1557'
class SimpleARCEnvManager:
    """
    Simple environment manager for testing without Ray.
    Manages multiple ARCEnv instances directly.
    """
    
    def __init__(self, num_envs=8, game_id='vc33-6ae7bf49eea5'):
        """Initialize multiple ARC environments."""
        from agent_system.environments.env_package.arcagi.envs import ARCEnv
        
        self.num_envs = num_envs
        self.game_id = game_id
        self.envs = []
        
        logger.info(f"Initializing {num_envs} ARCEnv instances...")
        for i in range(num_envs):
            env = ARCEnv(
                mode='both',
                game_id=game_id,
                api_key=os.getenv('ARC_API_KEY'),
                persistence_enabled=True
            )
            self.envs.append(env)
        logger.info(f"All {num_envs} environments initialized")
    
    def reset_all(self):
        """Reset all environments and send initial RESET."""
        logger.info("Resetting all environments...")
        
        for i, env in enumerate(self.envs):
            # Step 1: Open scorecard (ARCEnv.reset only opens scorecard now)
            obs, info = env.reset()
            logger.info(f"  Env {i}: Scorecard opened, state={info['state']}, guid={info['guid']}")
            
            # Step 2: Send RESET action to start game
            obs, reward, done, info = env.step(action=0, action_data=None)
            logger.info(f"  Env {i}: RESET sent, state={info['state']}, score={info['score']}, guid={info['guid']}")
    
    def replay_action_sequence(self, env_id, action_sequence, playback_fps=5):
        """
        Replay an action sequence on a specific environment.
        
        Args:
            env_id: Environment index
            action_sequence: List of action dictionaries
            playback_fps: Actions per second (rate limiting)
        
        Returns:
            (final_score, final_state)
        """
        env = self.envs[env_id]
        target_frame_time = 1.0 / playback_fps
        
        final_score = 0
        final_state = "NOT_PLAYED"
        
        for idx, action_record in enumerate(action_sequence):
            loop_start_time = time.time()
            
            # Extract action information
            text_action = action_record['text_action']
            action_id = action_record['action_id']
            action_data = action_record['action_data']
            
            # Execute action
            obs, reward, done, info = env.step(action_id, action_data)
            final_score = info['score']
            final_state = info['state']
            
            # Log progress every 100 actions
            if idx % 100 == 0 or idx == 0:
                logger.info(f"    [Env {env_id}] Action {idx}/{len(action_sequence)}: "
                           f"{text_action[:30]}, score={final_score}, state={final_state}, guid={info['guid'][:8]}...")
            
            # Rate limiting
            elapsed_time = time.time() - loop_start_time
            sleep_time = max(0, target_frame_time - elapsed_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        logger.info(f"  [Env {env_id}] Replay complete: final_score={final_score}, final_state={final_state}")
        return final_score, final_state
    
    def reset_single_env(self, env_id):
        """Reset a single environment (open new scorecard, don't send RESET)."""
        env = self.envs[env_id]
        
        # ARCEnv.reset() opens scorecard, doesn't send RESET
        obs, info = env.reset()
        logger.info(f"  [Env {env_id}] Scorecard opened: state={info['state']}, guid='{info['guid']}'")
        
        return obs, info
    
    def close_all(self):
        """Close all environments."""
        for env in self.envs:
            env.close()


def generate_action_sequence(num_actions=500):
    """
    Generate a test action sequence.
    
    Args:
        num_actions: Total number of actions (including initial RESET)
    
    Returns:
        List of action dicts
    """
    action_sequence = []
    
    # First action is RESET
    action_sequence.append({
        'text_action': 'RESET',
        'action_id': 0,
        'action_data': None,
        'score_before': 0,
        'score_after': 0,
        'state_after': 'NOT_FINISHED'
    })
    
    # Remaining actions are ACTION6 clicks at random coordinates
    for i in range(1, num_actions):
        x = np.random.randint(0, 64)
        y = np.random.randint(0, 64)
        action_sequence.append({
            'text_action': f'<answer>({x}, {y})</answer>',
            'action_id': 6,
            'action_data': {'x': x, 'y': y},
            'score_before': i-1,
            'score_after': i,
            'state_after': 'NOT_FINISHED'
        })
    
    return action_sequence


def test_sequential_sync():
    """
    Test Case 1: Sequential synchronization (one by one).
    Syncs 7 environments to environment 7 sequentially.
    """
    logger.info("\n" + "=" * 80)
    logger.info("TEST 1: Sequential Synchronization")
    logger.info("=" * 80)
    
    # Create environment manager
    env_manager = SimpleARCEnvManager(num_envs=8, game_id='vc33-6ae7bf49eea5')
    
    # Reset all environments (sends initial RESET to each)
    env_manager.reset_all()
    
    # Generate test action sequence (500 actions including RESET)
    logger.info(f"\nGenerating test action sequence...")
    test_sequence = generate_action_sequence(num_actions=500)
    logger.info(f"Generated {len(test_sequence)} actions")
    logger.info(f"  Action 0: {test_sequence[0]['text_action']} (id={test_sequence[0]['action_id']})")
    logger.info(f"  Action 1: {test_sequence[1]['text_action'][:30]} (id={test_sequence[1]['action_id']})")
    
    # Simulate env 7 having completed the sequence (for testing purposes)
    logger.info(f"\nSimulating env 7 as high-performer with score={len(test_sequence)-1}")
    
    # Now sync environments 0-6 to env 7
    logger.info(f"\nSynchronizing 7 environments sequentially...")
    start_time = time.time()
    
    success_count = 0
    failed_envs = []
    
    for target_env_id in range(7):
        logger.info(f"\n--- Syncing env {target_env_id} to env 7 ---")
        
        try:
            # Step 1: Reset target environment (opens new scorecard)
            logger.info(f"  Step 1: Resetting env {target_env_id}...")
            env_manager.reset_single_env(target_env_id)
            
            # Step 2: Replay action sequence
            logger.info(f"  Step 2: Replaying {len(test_sequence)} actions...")
            replay_start = time.time()
            
            final_score, final_state = env_manager.replay_action_sequence(
                env_id=target_env_id,
                action_sequence=test_sequence,
                playback_fps=5
            )
            
            replay_duration = time.time() - replay_start
            logger.info(f"  Step 3: Replay completed in {replay_duration:.2f}s")
            logger.info(f"  Final: score={final_score}, state={final_state}")
            
            success_count += 1
            logger.info(f"  SUCCESS: Env {target_env_id} synchronized")
            
        except Exception as e:
            logger.error(f"  FAILED: Env {target_env_id} - {e}")
            import traceback
            traceback.print_exc()
            failed_envs.append(target_env_id)
    
    total_duration = time.time() - start_time
    
    # Results
    logger.info(f"\n" + "=" * 80)
    logger.info(f"RESULTS - Sequential Synchronization:")
    logger.info(f"  Total time: {total_duration:.2f}s ({total_duration/60:.2f} minutes)")
    logger.info(f"  Successful: {success_count}/7 environments")
    logger.info(f"  Failed: {len(failed_envs)} environments {failed_envs}")
    logger.info(f"  Expected time (500 actions/env, 5 fps): {7 * 500 / 5:.2f}s ({7 * 500 / 5 / 60:.2f} minutes)")
    logger.info(f"=" * 80)
    
    # Cleanup
    env_manager.close_all()
    
    return success_count == 7


def test_simultaneous_sync():
    """
    Test Case 2: Simultaneous synchronization using threading.
    Syncs all 7 environments at the same time.
    """
    logger.info("\n" + "=" * 80)
    logger.info("TEST 2: Simultaneous Synchronization (Threading)")
    logger.info("=" * 80)
    
    import threading
    
    # Create environment manager
    env_manager = SimpleARCEnvManager(num_envs=8, game_id='vc33-6ae7bf49eea5')
    
    # Reset all environments
    env_manager.reset_all()
    
    # Generate test action sequence
    logger.info(f"\nGenerating test action sequence...")
    test_sequence = generate_action_sequence(num_actions=500)
    logger.info(f"Generated {len(test_sequence)} actions")
    
    # Shared state for thread results
    results = {}
    results_lock = threading.Lock()
    
    def sync_env_thread(target_env_id):
        """Thread function to synchronize one environment."""
        try:
            logger.info(f"[Thread {target_env_id}] Starting synchronization...")
            
            # Reset environment
            env_manager.reset_single_env(target_env_id)
            
            # Replay actions
            replay_start = time.time()
            final_score, final_state = env_manager.replay_action_sequence(
                env_id=target_env_id,
                action_sequence=test_sequence,
                playback_fps=5
            )
            replay_duration = time.time() - replay_start
            
            with results_lock:
                results[target_env_id] = {
                    'success': True,
                    'final_score': final_score,
                    'final_state': final_state,
                    'duration': replay_duration
                }
            
            logger.info(f"[Thread {target_env_id}] SUCCESS in {replay_duration:.2f}s")
            
        except Exception as e:
            logger.error(f"[Thread {target_env_id}] FAILED: {e}")
            import traceback
            traceback.print_exc()
            
            with results_lock:
                results[target_env_id] = {
                    'success': False,
                    'error': str(e),
                    'duration': 0
                }
    
    # Launch threads for simultaneous synchronization
    logger.info(f"\nLaunching 7 threads for simultaneous synchronization...")
    start_time = time.time()
    
    threads = []
    for target_env_id in range(7):
        thread = threading.Thread(target=sync_env_thread, args=(target_env_id,))
        thread.start()
        threads.append(thread)
    
    logger.info(f"All 7 threads launched, waiting for completion...")
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join()
    
    total_duration = time.time() - start_time
    
    # Analyze results
    success_count = sum(1 for r in results.values() if r['success'])
    failed_envs = [env_id for env_id, r in results.items() if not r['success']]
    
    # Results
    logger.info(f"\n" + "=" * 80)
    logger.info(f"RESULTS - Simultaneous Synchronization:")
    logger.info(f"  Total time: {total_duration:.2f}s ({total_duration/60:.2f} minutes)")
    logger.info(f"  Successful: {success_count}/7 environments")
    logger.info(f"  Failed: {len(failed_envs)} environments {failed_envs}")
    logger.info(f"  Expected time (parallel): ~{500 / 5:.2f}s (~{500 / 5 / 60:.2f} minutes)")
    logger.info(f"  API load: 7 envs × 5 fps = ~35 actions/second to API")
    logger.info(f"=" * 80)
    
    # Print individual results
    logger.info(f"\nIndividual Environment Results:")
    for env_id in range(7):
        if env_id in results:
            r = results[env_id]
            if r['success']:
                logger.info(f"  Env {env_id}: SUCCESS - score={r['final_score']}, "
                           f"state={r['final_state']}, duration={r['duration']:.2f}s")
            else:
                logger.info(f"  Env {env_id}: FAILED - {r['error']}")
    
    # Cleanup
    env_manager.close_all()
    
    return success_count == 7


def test_staggered_sync():
    """
    Test Case 3: Staggered synchronization (batches of 2-3).
    Syncs environments in small batches to balance speed and API load.
    """
    logger.info("\n" + "=" * 80)
    logger.info("TEST 3: Staggered Synchronization (Batches of 3)")
    logger.info("=" * 80)
    
    import threading
    
    # Create environment manager
    env_manager = SimpleARCEnvManager(num_envs=8, game_id='vc33-6ae7bf49eea5')
    
    # Reset all environments
    env_manager.reset_all()
    
    # Generate test action sequence
    test_sequence = generate_action_sequence(num_actions=500)
    logger.info(f"Generated {len(test_sequence)} actions")
    
    # Batch configuration
    batch_size = 3
    batches = [list(range(i, min(i+batch_size, 7))) for i in range(0, 7, batch_size)]
    logger.info(f"\nBatches: {batches}")
    
    results = {}
    results_lock = threading.Lock()
    
    def sync_env_thread(target_env_id):
        """Thread function to synchronize one environment."""
        try:
            env_manager.reset_single_env(target_env_id)
            
            replay_start = time.time()
            final_score, final_state = env_manager.replay_action_sequence(
                env_id=target_env_id,
                action_sequence=test_sequence,
                playback_fps=5
            )
            replay_duration = time.time() - replay_start
            
            with results_lock:
                results[target_env_id] = {
                    'success': True,
                    'final_score': final_score,
                    'final_state': final_state,
                    'duration': replay_duration
                }
            
        except Exception as e:
            logger.error(f"[Env {target_env_id}] FAILED: {e}")
            with results_lock:
                results[target_env_id] = {'success': False, 'error': str(e)}
    
    # Process batches
    start_time = time.time()
    
    for batch_idx, batch_env_ids in enumerate(batches):
        logger.info(f"\nProcessing batch {batch_idx+1}/{len(batches)}: {batch_env_ids}")
        
        # Launch threads for this batch
        threads = []
        for env_id in batch_env_ids:
            thread = threading.Thread(target=sync_env_thread, args=(env_id,))
            thread.start()
            threads.append(thread)
        
        # Wait for batch to complete
        for thread in threads:
            thread.join()
        
        logger.info(f"Batch {batch_idx+1} completed")
    
    total_duration = time.time() - start_time
    
    # Analyze results
    success_count = sum(1 for r in results.values() if r['success'])
    failed_envs = [env_id for env_id, r in results.items() if not r['success']]
    
    # Results
    logger.info(f"\n" + "=" * 80)
    logger.info(f"RESULTS - Staggered Synchronization:")
    logger.info(f"  Total time: {total_duration:.2f}s ({total_duration/60:.2f} minutes)")
    logger.info(f"  Successful: {success_count}/7 environments")
    logger.info(f"  Failed: {len(failed_envs)} environments {failed_envs}")
    logger.info(f"  Expected time (batches of {batch_size}): ~{len(batches) * 500 / 5:.2f}s")
    logger.info(f"  Max API load: {batch_size} envs × 5 fps = {batch_size * 5} actions/second")
    logger.info(f"=" * 80)
    
    # Cleanup
    env_manager.close_all()
    
    return success_count == 7


def test_single_env_detailed():
    """
    Test Case 4: Detailed single environment test.
    Tests one environment thoroughly to identify the exact failure point.
    """
    logger.info("\n" + "=" * 80)
    logger.info("TEST 4: Detailed Single Environment Test")
    logger.info("=" * 80)
    
    from agent_system.environments.env_package.arcagi.envs import ARCEnv
    
    # Create single environment
    logger.info("Creating single ARCEnv instance...")
    env = ARCEnv(
        mode='both',
        game_id='vc33-6ae7bf49eea5',
        api_key=os.getenv('ARC_API_KEY'),
        persistence_enabled=True
    )
    
    logger.info("\n--- Phase 1: Initial Reset and First RESET ---")
    
    # Phase 1: Open scorecard (doesn't send RESET)
    logger.info("Step 1: Calling env.reset() - opens scorecard only")
    obs, info = env.reset()
    logger.info(f"  Result: state={info['state']}, score={info['score']}, guid='{info['guid']}'")
    logger.info(f"  card_id: {env.card_id}")
    logger.info(f"  current_guid: '{env.current_guid}'")
    
    # Phase 2: Send first RESET action to start game
    logger.info("\nStep 2: Sending RESET action (action_id=0)")
    logger.info(f"  current_guid before RESET: '{env.current_guid}'")
    
    obs, reward, done, info = env.step(action=0, action_data=None)
    logger.info(f"  Result: state={info['state']}, score={info['score']}, guid='{info['guid']}'")
    logger.info(f"  current_guid after RESET: '{env.current_guid}'")
    
    # Phase 3: Send a few ACTION6 clicks
    logger.info("\n--- Phase 2: Send ACTION6 clicks ---")
    
    for i in range(5):
        x, y = np.random.randint(0, 64), np.random.randint(0, 64)
        logger.info(f"\nStep {i+3}: Sending ACTION6 at ({x}, {y})")
        logger.info(f"  current_guid before action: '{env.current_guid}'")
        
        obs, reward, done, info = env.step(action=6, action_data={'x': x, 'y': y})
        logger.info(f"  Result: state={info['state']}, score={info['score']}, guid='{info['guid']}'")
    
    # Phase 4: Reset and replay
    logger.info("\n--- Phase 3: Reset and Replay Sequence ---")
    
    logger.info("Step: Opening new scorecard (env.reset)")
    obs, info = env.reset()
    logger.info(f"  Result: state={info['state']}, score={info['score']}, guid='{info['guid']}'")
    logger.info(f"  card_id: {env.card_id}")
    logger.info(f"  current_guid: '{env.current_guid}'")
    
    # Replay RESET action
    logger.info("\nStep: Replaying RESET action")
    logger.info(f"  current_guid before RESET: '{env.current_guid}'")
    
    obs, reward, done, info = env.step(action=0, action_data=None)
    logger.info(f"  Result: state={info['state']}, score={info['score']}, guid='{info['guid']}'")
    logger.info(f"  current_guid after RESET: '{env.current_guid}'")
    
    # Replay a few ACTION6 clicks
    logger.info("\nStep: Replaying ACTION6 clicks...")
    for i in range(5):
        x, y = np.random.randint(0, 64), np.random.randint(0, 64)
        logger.info(f"  Action {i+1}: ACTION6 at ({x}, {y})")
        obs, reward, done, info = env.step(action=6, action_data={'x': x, 'y': y})
        logger.info(f"    Result: state={info['state']}, score={info['score']}")
    
    logger.info(f"\n" + "=" * 80)
    logger.info("TEST 4 COMPLETE: No errors detected in single environment")
    logger.info(f"=" * 80)
    
    # Cleanup
    env.close()
    
    return True


if __name__ == "__main__":
    # Check for API key
    if not os.getenv('ARC_API_KEY'):
        logger.error("ERROR: ARC_API_KEY environment variable not set")
        logger.error("Please set your API key: export ARC_API_KEY='your-key-here'")
        exit(1)
    
    logger.info("\n\n")
    logger.info("*" * 80)
    logger.info("SYNCHRONIZATION UNIT TESTS - Simple Version (No Ray)")
    logger.info("*" * 80)
    
    # Run tests
    test_results = {}
    
    # Test 4: Detailed single environment (run first for debugging)
    logger.info("\n")
    test_results['detailed_single'] = test_single_env_detailed()
    
    # Test 1: Sequential synchronization
    logger.info("\n")
    test_results['sequential'] = test_sequential_sync()
    
    # Test 2: Simultaneous synchronization
    logger.info("\n")
    test_results['simultaneous'] = test_simultaneous_sync()
    
    # Test 3: Staggered synchronization
    logger.info("\n")
    test_results['staggered'] = test_staggered_sync()
    
    # Summary
    logger.info("\n\n")
    logger.info("*" * 80)
    logger.info("TEST SUMMARY")
    logger.info("*" * 80)
    logger.info(f"Detailed Single Env: {'PASS' if test_results['detailed_single'] else 'FAIL'}")
    logger.info(f"Sequential Sync: {'PASS' if test_results['sequential'] else 'FAIL'}")
    logger.info(f"Simultaneous Sync: {'PASS' if test_results['simultaneous'] else 'FAIL'}")
    logger.info(f"Staggered Sync: {'PASS' if test_results['staggered'] else 'FAIL'}")
    logger.info("*" * 80)
    
    all_passed = all(test_results.values())
    if all_passed:
        logger.info("\nALL TESTS PASSED")
    else:
        logger.error("\nSOME TESTS FAILED")
    
    exit(0 if all_passed else 1)

