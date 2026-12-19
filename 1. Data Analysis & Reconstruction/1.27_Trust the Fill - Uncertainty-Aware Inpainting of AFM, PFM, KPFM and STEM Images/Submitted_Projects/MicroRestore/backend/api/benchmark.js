import {endpoint} from '../utils/response.js';
import {benchmark} from '../services/benchmark.js';
export default endpoint({GET: () => Response.json(benchmark())},{frontend:true});
